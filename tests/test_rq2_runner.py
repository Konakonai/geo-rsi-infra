"""Unit tests for rq2_runner.py (5-arm policies, inspect tool, annotator, paired stats)."""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from rq2_runner import (
    ARMS,
    RQ2_CALIBRATE_RASTER_PY,
    RQ2_INSPECT_GEO_PY,
    _compare_pair,
    _exact_mcnemar_p,
    _paired_bootstrap_ci,
    annotate_trajectory,
    build_randomized_schedule,
    make_rq2_policy,
)


def test_policies_and_tool_xml():
    for arm in ARMS:
        p = make_rq2_policy(arm)
        assert p.name == arm
        if arm in ("a4_tool", "a5_rules_tool"):
            assert "inspect_geo.py" in p.workspace_tools
        else:
            assert not p.workspace_tools
        if arm == "a3_rules_notrunc":
            assert p.obs_head >= 20000
            assert "head" in p.system_prompt.lower() and "elementtree" in p.system_prompt.lower()

    # Run RQ2_INSPECT_GEO_PY on real Vienna c01 data and ensure BOA_ADD_OFFSET = -1000 is surfaced!
    c01_data = Path(__file__).resolve().parents[1] / "benchmarks/cases/c01_park_ndvi/input/data"
    if c01_data.exists():
        with tempfile.TemporaryDirectory() as td:
            tp = Path(td) / "inspect_geo.py"
            tp.write_text(RQ2_INSPECT_GEO_PY, encoding="utf-8")
            proc = subprocess.run([sys.executable, str(tp), str(c01_data)], capture_output=True, text=True, check=True)
            assert "BOA_ADD_OFFSET" in proc.stdout and "-1000" in proc.stdout
            assert "BOA_QUANTIFICATION_VALUE" in proc.stdout and "10000" in proc.stdout
            print("RQ2_INSPECT_GEO_PY verified on real Vienna c01 XML (len=", len(proc.stdout), ")")


def test_mechanism_annotator():
    with tempfile.TemporaryDirectory() as td:
        ad = Path(td)
        # Case 1: self-truncation missed -500
        (ad / "log.jsonl").write_text(
            json.dumps(
                {
                    "event": "tool_exec",
                    "step": 1,
                    "command": "grep -i offset data/S2/MTD_MSIL2A.xml | head -40",
                    "output": "<GIPP_FILENAME>foo_B04</GIPP_FILENAME>",
                }
            )
            + "\n",
            encoding="utf-8",
        )
        m1 = annotate_trajectory(ad, {"offset": -500.0, "quant": 10000.0})
        assert m1["attempted_meta_read"] is True
        assert m1["used_self_truncation"] is True
        assert m1["key_fact_in_obs"] is False
        assert m1["invoked_tool"] is False

        # Case 2: tool invoked, -500 surfaced, code uses it
        (ad / "log.jsonl").write_text(
            json.dumps(
                {
                    "event": "tool_exec",
                    "step": 1,
                    "command": "python3 /work/tools/inspect_geo.py data",
                    "output": "<BOA_ADD_OFFSET {'band_id': '3'}> = -500\n<BOA_QUANTIFICATION_VALUE> = 5000",
                }
            )
            + "\n",
            encoding="utf-8",
        )
        (ad / "solve.py").write_text("b4 = (raw - 500) / 5000.0\n", encoding="utf-8")
        m2 = annotate_trajectory(ad, {"offset": -500.0, "quant": 5000.0})
        assert m2["invoked_tool"] is True
        assert m2["used_self_truncation"] is False
        assert m2["key_fact_in_obs"] is True
        assert m2["quant_in_obs"] is True
        assert m2["used_fact_in_code"] is True


def test_paired_stats():
    # Exact McNemar: 20 discordant pairs (18 vs 2) -> p < 0.001
    p = _exact_mcnemar_p(18, 2)
    assert p < 0.001, f"Expected p < 0.001, got {p}"
    # Symmetric 10 vs 10 -> p = 1.0
    assert abs(_exact_mcnemar_p(10, 10) - 1.0) < 1e-9
    # Bootstrap CI on +0.25 paired diff (20 wins, 0 losses, 60 ties)
    diffs = [1] * 20 + [0] * 60
    lo, hi = _paired_bootstrap_ci(diffs)
    assert 0.14 < lo < 0.25 < hi < 0.36, f"Unexpected CI: {(lo, hi)}"
    print(f"Paired stats OK: McNemar(18,2)={p:.6f}, CI95(+25pp, n=80)={[lo, hi]}")


def test_p0_audit_fixes():
    # 1. Randomized within-instance schedule (never arm-blocked!)
    sched = build_randomized_schedule(["c1", "c2", "c3", "c4"], ["a4_tool", "a5_rules_tool", "a7_active_calib_tool"], schedule_seed=42)
    assert len(sched) == 12
    # Each consecutive block of 3 must belong to the same instance and cover all 3 arms
    for b in range(4):
        blk = sched[b * 3 : (b + 1) * 3]
        assert len({cid for _, cid in blk}) == 1
        assert {arm for arm, _ in blk} == {"a4_tool", "a5_rules_tool", "a7_active_calib_tool"}

    # 2. calibrate_raster.py must fail closed (rc=2) on unsupported Landsat XML rather than silent identity!
    with tempfile.TemporaryDirectory() as td:
        tp = Path(td) / "calibrate_raster.py"
        tp.write_text(RQ2_CALIBRATE_RASTER_PY, encoding="utf-8")
        # --help exits 0
        hp = subprocess.run([sys.executable, str(tp), "--help"], capture_output=True, text=True)
        assert hp.returncode == 0 and "Usage:" in hp.stdout
        # Unsupported XML + uint16 GeoTIFF -> must exit 2
        src = Path(td) / "src"
        src.mkdir()
        (src / "LC08_MTL.xml").write_text("<LANDSAT><REFLECTANCE_MULT_BAND_4>0.0000275</REFLECTANCE_MULT_BAND_4></LANDSAT>", encoding="utf-8")
        import numpy as np, rasterio
        from rasterio.transform import from_origin
        with rasterio.open(src / "B4.tif", "w", driver="GTiff", height=4, width=4, count=1, dtype="uint16", crs="EPSG:4326", transform=from_origin(0, 1, 0.1, 0.1)) as ds:
            ds.write(np.full((4, 4), 10000, dtype=np.uint16), 1)
        proc = subprocess.run([sys.executable, str(tp), str(src), str(Path(td) / "out")], capture_output=True, text=True)
        assert proc.returncode == 2, f"Expected fail-closed rc=2, got rc={proc.returncode} out={proc.stdout} err={proc.stderr}"

    # 3. Non-tautological used_calibrated_dir check: invoking calibrate_raster.py alone does NOT set used_fact_in_code!
    with tempfile.TemporaryDirectory() as td:
        ad = Path(td)
        (ad / "log.jsonl").write_text(
            json.dumps({
                "event": "tool_exec", "step": 1, "exit_code": 0,
                "command": "python3 /work/tools/calibrate_raster.py data calibrated_data",
                "output": "CALIBRATED B04.tif -> calibrated_data/B04.tif | physical = (DN + (-1000)) / 10000",
            }) + "\n",
            encoding="utf-8",
        )
        (ad / "solve.py").write_text("import rasterio\nds = rasterio.open('data/B04.tif')\n", encoding="utf-8")
        m = annotate_trajectory(ad, {"offset": -1000.0, "quant": 10000.0})
        assert m["invoked_active_calib"] is True
        assert m["used_fact_in_code"] is False

    # 4. Proper NI & TOST fields in _compare_pair: zero variance (se == 0) must return None (NOT hardcoded 0.0!)
    ra = {f"i{k}": {"pass": k < 80} for k in range(100)}
    rb = {f"i{k}": {"pass": k < 80} for k in range(100)}
    cmp_eq = _compare_pair(ra, rb, list(ra.keys()), ni_margin=0.075)
    assert cmp_eq["se"] == 0.0
    assert cmp_eq["ni_one_sided_p"] is None and cmp_eq["tost_p"] is None

    # Non-zero variance pair produces valid numeric NI/TOST p-values
    ra2 = {f"i{k}": {"pass": k < 82} for k in range(100)}
    rb2 = {f"i{k}": {"pass": k < 80} for k in range(100)}
    cmp_pos = _compare_pair(ra2, rb2, list(ra2.keys()), ni_margin=0.075)
    assert cmp_pos["se"] is not None and cmp_pos["se"] > 0
    assert cmp_pos["ni_one_sided_p"] is not None and cmp_pos["ni_one_sided_p"] < 0.001
    assert cmp_pos["tost_p"] is not None and cmp_pos["tost_p"] < 0.005

    # 5. system_suffix passthrough & non-generic calibrate_raster docstring
    p_muse = make_rq2_policy("a7_active_calib_tool", system_suffix="Reasoning strength: high")
    assert "Reasoning strength: high" in p_muse.system_prompt
    assert "Generic metadata-driven" not in RQ2_CALIBRATE_RASTER_PY
    assert "Sentinel-2 L2A" in RQ2_CALIBRATE_RASTER_PY

    # 6. Registry near-duplicate enforcement: missing source_id/window MUST fail closed under require_source_meta=True
    from benchmarks.registry import assert_zero_overlap, compute_struct_key

    try:
        compute_struct_key({"family": "R", "city": "vienna"}, "case_01", require_source_meta=True)
        raise AssertionError("Expected ValueError when source_id/window missing")
    except ValueError as e:
        assert "source_id" in str(e) and "window/aoi" in str(e)

    k1 = compute_struct_key(
        {"family": "R", "city": "vienna", "source_id": "S2A_T33UWP_20250712", "window": [100, 100, 512, 512], "offset": -1000},
        "case_01",
        require_source_meta=True,
    )
    k2 = compute_struct_key(
        {"family": "R", "city": "vienna", "source_id": "S2A_T33UWP_20250712", "window": [100, 100, 512, 512], "offset": -1000},
        "renamed_case_99",
        require_source_meta=True,
    )
    assert k1 == k2, "Near-duplicate with different case name must yield identical struct_key!"

    # Also verify assert_zero_overlap catches internal near-duplicates across renamed cases
    with tempfile.TemporaryDirectory() as td:
        cand = Path(td) / "cand"
        reg_f = Path(td) / "reg.json"
        reg_f.write_text(json.dumps({"schema_version": 2, "entries": []}), encoding="utf-8")
        for cid in ("c_a", "c_b"):
            (cand / cid / "input" / "data").mkdir(parents=True)
            (cand / cid / "input" / "prompt.md").write_text(f"Prompt {cid}", encoding="utf-8")
        (cand / "manifest.json").write_text(
            json.dumps({
                "instances": [
                    {"case": "c_a", "family": "R", "city": "vienna", "source_id": "S2A_T33UWP_20250712", "window": [0, 0, 256, 256]},
                    {"case": "c_b", "family": "R", "city": "vienna", "source_id": "S2A_T33UWP_20250712", "window": [0, 0, 256, 256]},
                ]
            }),
            encoding="utf-8",
        )
        try:
            assert_zero_overlap(cand, registry_path=reg_f, require_source_meta=True)
            raise AssertionError("Expected internal near-duplicate collision")
        except AssertionError as e:
            assert "INTERNAL_NEAR_DUP" in str(e)

    print("P0 + review.md audit fixes verified (randomized schedule, fail-closed calibrator, non-tautological annotator, TOST/NI se=0, system_suffix, strict registry)!")


if __name__ == "__main__":
    test_policies_and_tool_xml()
    test_mechanism_annotator()
    test_paired_stats()
    test_p0_audit_fixes()
    print("ALL RQ2 RUNNER TESTS PASSED!")

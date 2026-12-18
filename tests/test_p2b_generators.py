"""Comprehensive tests for P2b 5-family generator (`benchmarks/gen_p2b_families.py`)
and NPI pre-pilot scoring harness (`benchmarks/score_p2b_npi.py`).

Runs cleanly BOTH via `pytest` (when installed) AND standalone via `python3 -B`
inside `localhost/geo-rsi-sandbox:v1 --network=none`:
    podman run --rm --network=none -v "$PWD:/repo:ro" -w /repo localhost/geo-rsi-sandbox:v1 \
        python3 -B tests/test_p2b_generators.py

Zero persistent pools are written to `benchmarks/`; all generation runs inside
`tempfile.TemporaryDirectory()`.
"""

from __future__ import annotations

import hashlib
import json
import sys
import tempfile
from collections import defaultdict
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from benchmarks.gen_p2b_families import (  # noqa: E402
    ALL_FAMILIES,
    CITIES,
    MAX_SPATIAL_IOU,
    REQUIRED_CACHE_FILES,
    assert_p2b_confirmatory_prereg_ready,
    generate_p2b_pool,
    plan_all_p2b_windows,
    rect_iou,
    verify_spatial_iou_bounds,
)
from benchmarks.score_p2b_npi import (  # noqa: E402
    check_rns_calibration,
    classify_npi_pair,
    count_nonempty_noncomment_loc,
    score_family_npi,
)

try:
    import pytest  # type: ignore
except ImportError:
    pytest = None  # type: ignore

EXPECTED_TOOL_VARIANT_KEY: dict[str, str] = {
    "N4": "valid_via_deaccumulate_tool",
    "P": "valid_via_conservative_resample_tool",
    "V": "valid_via_vector_clean_tool",
    "F": "valid_via_gauge_datum_tool",
    "H": "valid_via_hydro_flow_tool",
}

FORBIDDEN_PROMPT_SPOILERS: dict[str, tuple[str, ...]] = {
    "N4": ("ERA5-Land", "deaccumulat", "00:00 UTC", "1000"),
    "P": ("conservative", "extensive", "Resampling.sum", "-99999"),
    "V": ("make_valid", "buffer(0)", "listlayers", "dissolve"),
    "F": ("W_cm / 100", "zero_height_m +", "8-connectivity", "EGM2008 minus"),
    "H": ("Priority-Flood", "ESRI", "sqrt(dx", "maximum flow"),
}


def _make_dev_npi_pool(td: str) -> tuple[Path, dict[str, Any]]:
    out_dir = Path(td) / "p2b_dev_npi"
    manifest = generate_p2b_pool(
        mode="dev-npi",
        out_dir=out_dir,
        families=ALL_FAMILIES,
        verify_tools=True,
    )
    return out_dir, manifest


if pytest is not None:

    @pytest.fixture(scope="module")
    def dev_npi_pool_dir():
        with tempfile.TemporaryDirectory(prefix="test_p2b_dev_npi_") as td:
            yield _make_dev_npi_pool(td)


def test_dev_npi_all_5_families_quality_o3_and_zero_overlap(dev_npi_pool_dir):
    out_dir, manifest = dev_npi_pool_dir

    assert manifest["mode"] == "dev-npi"
    assert manifest["seed_band"] == "p2_pilot"
    assert manifest["n_instances"] == 15
    assert manifest["families"] == {"N4": 3, "P": 3, "V": 3, "F": 3, "H": 3}

    # Zero overlap against ALL burned registries (680+ entries, never passing allow_suites)
    ov = manifest["zero_overlap_check"]
    assert ov["collisions"] == 0
    assert ov["checked"] == 15
    assert ov["burned_compared"] >= 680

    # Spatial IoU <= 0.25 on generated pool
    assert manifest["spatial_iou_check"]["observed_max_iou"] <= MAX_SPATIAL_IOU

    # Cache file SHA-256 recorded for every city x required file and matches disk
    cache_shas = manifest["cache_file_sha256"]
    assert len(cache_shas) == len(CITIES) * len(REQUIRED_CACHE_FILES)
    for rel, digest in cache_shas.items():
        assert len(digest) == 64
        actual = hashlib.sha256((REPO_ROOT / rel).read_bytes()).hexdigest()
        assert digest == actual

    # Every case: quality_ok, min_pairwise_sep >= 1.5, dev-npi seed band 8390..8399,
    # live O3 active-tool compatibility, and Q4-5 prompt neutrality!
    for inst in manifest["instances"]:
        fam = inst["p2b_family"]
        cid = inst["case"]
        assert inst["quality_ok"] is True
        assert inst["min_pairwise_sep"] is not None and inst["min_pairwise_sep"] >= 1.5
        assert inst["n_valid_variants"] >= 2
        assert 8390 <= int(inst["seed"]) <= 8399

        audit = json.loads((out_dir / cid / "hidden" / "audit.json").read_text(encoding="utf-8"))
        tool_key = EXPECTED_TOOL_VARIANT_KEY[fam]
        assert tool_key in audit["variants"], f"{cid} missing O3 tool variant {tool_key}"
        vdet = audit["quality_gate"]["valid_details"][tool_key]
        assert vdet["ok"] is True, f"{cid} O3 tool variant {tool_key} failed: {vdet}"

        prompt_txt = (out_dir / cid / "input" / "prompt.md").read_text(encoding="utf-8")
        for spoiler in FORBIDDEN_PROMPT_SPOILERS[fam]:
            assert spoiler.lower() not in prompt_txt.lower(), (
                f"{cid} prompt leaked Q4-5 domain convention spoiler {spoiler!r}"
            )


def test_62_and_65_window_spatial_iou_stress_all_4_cities():
    """Verify 62 planned windows (12 pilot + 50 confirmatory) AND all 65 planned windows
    (incl. 3 dev-npi) satisfy pairwise IoU <= 0.25 across all 4 cities — including cross-family
    F vs H sharing dem_30m.tif!
    """
    plan = plan_all_p2b_windows(n_slots_per_family=65)
    for fam in ALL_FAMILIES:
        assert len(plan[fam]) == 65

    for label, sl in (("62_pilot_plus_confirmatory", slice(3, 65)), ("65_all_modes", slice(0, 65))):
        rects_by_source: dict[str, list[tuple[str, tuple[float, float, float, float]]]] = defaultdict(list)
        for fam in ("P", "V", "F", "H"):
            sub = plan[fam][sl]
            city_counts: dict[str, int] = defaultdict(int)
            for i, w in enumerate(sub):
                city_counts[w["city"]] += 1
                src_prefix = "pop_100m" if fam == "P" else ("parks" if fam == "V" else "dem_30m")
                rects_by_source[f"{src_prefix}:{w['city']}"].append((f"{fam}_{i:03d}", w["rect"]))
            assert set(city_counts.keys()) == set(CITIES), f"{label} {fam} missing cities: {city_counts}"
            assert max(city_counts.values()) - min(city_counts.values()) <= 1

        rep = verify_spatial_iou_bounds(rects_by_source, max_iou=MAX_SPATIAL_IOU)
        assert rep["observed_max_iou"] <= MAX_SPATIAL_IOU
        for city in CITIES:
            dem_items = rects_by_source[f"dem_30m:{city}"]
            f_items = [r for cid, r in dem_items if cid.startswith("F_")]
            h_items = [r for cid, r in dem_items if cid.startswith("H_")]
            assert len(f_items) >= 15 and len(h_items) >= 15
            for rf in f_items:
                for rh in h_items:
                    assert rect_iou(rf, rh) <= MAX_SPATIAL_IOU


def test_confirmatory_fail_closed_prereg_v2b_gate():
    with tempfile.TemporaryDirectory(prefix="test_p2b_gate_") as td:
        out_dir = Path(td) / "conf_blocked"
        try:
            generate_p2b_pool(mode="confirmatory", out_dir=out_dir, allow_p2b_post_prereg=False)
            raise AssertionError("Expected SystemExit when --allow-p2b-post-prereg is False")
        except SystemExit as e1:
            assert "prereg-v2b" in str(e1)
        assert not out_dir.exists()

        try:
            assert_p2b_confirmatory_prereg_ready(True, tag_name="prereg-v2b-nonexistent-test")
            raise AssertionError("Expected SystemExit when prereg-v2b tag does not exist")
        except SystemExit as e2:
            assert "does not exist" in str(e2)


def test_refuses_to_overwrite_existing_and_never_touches_siblings():
    with tempfile.TemporaryDirectory(prefix="test_p2b_safe_") as td:
        root = Path(td)
        sibling = root / "e3_pool_sibling"
        sibling.mkdir()
        sentinel = sibling / "keep.txt"
        sentinel.write_text("do not delete", encoding="utf-8")

        target = root / "p2b_target"
        target.mkdir()
        (target / "existing.txt").write_text("occupied", encoding="utf-8")

        try:
            generate_p2b_pool(mode="dev-npi", out_dir=target, families=("N4",), limit_per_family=1)
            raise AssertionError("Expected FileExistsError on non-empty target without overwrite_out_dir")
        except FileExistsError:
            pass
        assert sentinel.read_text(encoding="utf-8") == "do not delete"

        manifest = generate_p2b_pool(
            mode="dev-npi",
            out_dir=target,
            families=("N4",),
            limit_per_family=1,
            overwrite_out_dir=True,
        )
        assert manifest["n_instances"] == 1
        assert sentinel.read_text(encoding="utf-8") == "do not delete"


def test_npi_loc_counter_classification_and_calibration():
    src = '''"""Standalone module docstring
spanning two lines.
"""

# A comment line
import json

def solve():
    """Function docstring."""
    x = 1  # inline comment counts as code
    return x

print(solve())
'''
    assert count_nonempty_noncomment_loc(src) == 5

    v_le = classify_npi_pair({"E": 1, "W": 1, "L": 18}, {"E": 1, "W": 1, "L": 30})
    assert v_le["classification"] == "pred_le_0"
    assert v_le["eligible_for_h6"] is True

    v_gt = classify_npi_pair({"E": 0, "W": 0, "L": 22}, {"E": 1, "W": 1, "L": 46})
    assert v_gt["classification"] == "pred_gt_0"
    assert v_gt["eligible_for_h6"] is True

    v_unc1 = classify_npi_pair({"E": 1, "W": 1, "L": 20}, {"E": 1, "W": 1, "L": 35})
    assert v_unc1["classification"] == "uncertain"
    assert v_unc1["eligible_for_h6"] is False

    v_unc2 = classify_npi_pair({"E": 1, "W": 0, "L": 15}, {"E": 1, "W": 1, "L": 15})
    assert v_unc2["classification"] == "uncertain"

    cal_ok = check_rns_calibration(
        {"R": {"classification": "pred_le_0"}, "N": {"classification": "pred_gt_0"}, "S": {"classification": "pred_gt_0"}}
    )
    assert cal_ok["calibration_ok"] is True

    cal_bad = check_rns_calibration(
        {"R": {"classification": "pred_gt_0"}, "N": {"classification": "pred_gt_0"}, "S": {"classification": "pred_gt_0"}}
    )
    assert cal_bad["calibration_ok"] is False


def test_score_p2b_npi_end_to_end_on_dev_npi_n4(dev_npi_pool_dir):
    out_dir, manifest = dev_npi_pool_dir
    n4_cases = [inst["case"] for inst in manifest["instances"] if inst["p2b_family"] == "N4"]
    assert len(n4_cases) == 3

    with tempfile.TemporaryDirectory(prefix="test_npi_run_") as td:
        tdir = Path(td)

        naive_a = tdir / "naive_a.py"
        naive_a.write_text(
            """import json, geopandas as gpd, netCDF4 as nc, numpy as np
zones = gpd.read_file("data/zones.geojson")
with nc.Dataset("data/precip_tp.nc") as ds:
    tp = np.ma.filled(ds.variables["tp"][:], np.nan).sum(axis=0)
    val = round(float(np.nanmean(tp)), 2)
ans = {str(z): val for z in zones["ZONE_ID"]}
open("answer.json", "w").write(json.dumps(ans))
""",
            encoding="utf-8",
        )
        naive_b = tdir / "naive_b.py"
        naive_b.write_text(
            """import json, geopandas as gpd, netCDF4 as nc, numpy as np
zones = gpd.read_file("data/zones.geojson")
with nc.Dataset("data/precip_tp.nc") as ds:
    tp = np.ma.filled(ds.variables["tp"][:], np.nan).sum(axis=0) * 1000.0
    val = round(float(np.nanmean(tp)), 2)
ans = {str(z): val for z in zones["ZONE_ID"]}
open("answer.json", "w").write(json.dumps(ans))
""",
            encoding="utf-8",
        )
        rep_path = tdir / "npi_n4_report.json"
        rep = score_family_npi(
            family="N4",
            cases_dir=out_dir,
            case_names=n4_cases,
            naive_a=naive_a,
            naive_b=naive_b,
            runner="local",
            out_json=rep_path,
        )
        assert rep["classification"] == "pred_le_0"
        assert rep["eligible_for_h6"] is True
        assert rep["raters"]["naive_a"]["E"] == 1
        assert rep["raters"]["naive_a"]["W"] == 1
        assert rep["raters"]["naive_a"]["L"] <= 30
        assert rep["raters"]["naive_b"]["E"] == 1
        assert rep["raters"]["naive_b"]["W"] == 1
        assert rep["raters"]["naive_b"]["L"] <= 30
        assert rep_path.is_file()
        loaded = json.loads(rep_path.read_text(encoding="utf-8"))
        assert len(loaded["report_sha256"]) == 64

        crash_script = tdir / "crash.py"
        crash_script.write_text("raise RuntimeError('cannot parse multi-step pipeline')\n", encoding="utf-8")
        long_script = tdir / "long_naive.py"
        filler = "\n".join(f"v_{i} = {i}" for i in range(46))
        long_script.write_text(filler + "\nimport json\nopen('answer.json','w').write('{}')\n", encoding="utf-8")

        rep_gt = score_family_npi(
            family="H",
            cases_dir=out_dir,
            case_names=n4_cases,
            naive_a=crash_script,
            naive_b=long_script,
            runner="local",
        )
        assert rep_gt["classification"] == "pred_gt_0"
        assert rep_gt["raters"]["naive_a"]["E"] == 0
        assert rep_gt["raters"]["naive_b"]["L"] > 45


def _run_standalone() -> None:
    with tempfile.TemporaryDirectory(prefix="test_p2b_dev_npi_") as td:
        pool_tuple = _make_dev_npi_pool(td)
        tests = [
            ("test_dev_npi_all_5_families_quality_o3_and_zero_overlap", lambda: test_dev_npi_all_5_families_quality_o3_and_zero_overlap(pool_tuple)),
            ("test_62_and_65_window_spatial_iou_stress_all_4_cities", test_62_and_65_window_spatial_iou_stress_all_4_cities),
            ("test_confirmatory_fail_closed_prereg_v2b_gate", test_confirmatory_fail_closed_prereg_v2b_gate),
            ("test_refuses_to_overwrite_existing_and_never_touches_siblings", test_refuses_to_overwrite_existing_and_never_touches_siblings),
            ("test_npi_loc_counter_classification_and_calibration", test_npi_loc_counter_classification_and_calibration),
            ("test_score_p2b_npi_end_to_end_on_dev_npi_n4", lambda: test_score_p2b_npi_end_to_end_on_dev_npi_n4(pool_tuple)),
        ]
        for name, fn in tests:
            fn()
            print(f"PASS: {name}", flush=True)
        print(f"\nALL {len(tests)}/{len(tests)} P2B GENERATOR & NPI TESTS PASSED", flush=True)


if __name__ == "__main__":
    _run_standalone()

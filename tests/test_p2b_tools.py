"""Comprehensive unit & O1-O6 non-oracle verification tests for P2b capsules and active tools.

Runnable both via pytest (host) and directly via `python3 -B tests/test_p2b_tools.py`
inside `localhost/geo-rsi-sandbox:v1 --network=none`.
"""

from __future__ import annotations

import csv
import json
import math
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import geopandas as gpd
import numpy as np
import pyogrio
import pyproj
import rasterio
from rasterio.transform import Affine, from_bounds, from_origin
from rasterio.warp import Resampling, reproject
from rasterio.windows import Window
from shapely.geometry import LineString, Point, Polygon

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from tools_rq2.capsules import K_N4 as FROZEN_K_N4, capsule_sha256
from tools_rq2.hydro_flow import (
    D8_OFFSETS,
    PRIORITY_FLOOD_EPS,
    compute_d8_flow_dir,
    compute_flow_accumulation,
    priority_flood_fill,
)
from tools_rq2.opaque_pack import pack_tool_file
from tools_rq2.p2b_capsules import (
    K_F,
    K_H,
    K_N4,
    K_P,
    K_V,
    P2B_ACTIVE_TOOLS,
    P2B_CAPSULES,
    P2B_DOMAIN_REF_SIGNATURES,
    P2B_TOOL_IO_SIGNATURES,
    PLACEBO_CUE,
    TOOL_ENCAPSULATION_NOTES,
    format_p2b_tool_pointer,
    p2b_capsule_sha256,
)

TOOLS_DIR = REPO_ROOT / "tools_rq2"
CACHE_VIENNA = REPO_ROOT / "benchmarks" / ".cache" / "cities" / "vienna"


def _run_py(script: Path, *args: str, check: bool = True) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, "-B", str(script), *args],
        capture_output=True,
        text=True,
        check=check,
    )


def _assert_no_answer_json(root: Path) -> None:
    found = list(root.rglob("answer.json"))
    assert not found, f"O2 violation: active tool wrote answer.json: {found}"


def test_p2b_capsules_and_o4_hygiene() -> None:
    # 1. K_N4 exact re-export from frozen tools_rq2.capsules
    assert K_N4 is FROZEN_K_N4
    assert p2b_capsule_sha256("N4") == capsule_sha256("N4") == (
        "d1c6278784f69a7635150bf90c74665f602433e5ba74306a47679377aab6ef83"
    )

    # 2. All 5 families registered, word counts within concise O4 target band
    assert set(P2B_CAPSULES.keys()) == {"N4", "P", "V", "F", "H"}
    assert set(P2B_ACTIVE_TOOLS.keys()) == {"N4", "P", "V", "F", "H"}
    assert set(TOOL_ENCAPSULATION_NOTES.keys()) == {"N4", "P", "V", "F", "H"}
    for fam in ("P", "V", "F", "H"):
        wc = len(P2B_CAPSULES[fam].split())
        assert 130 <= wc <= 190, f"Capsule {fam} word count {wc} outside [130, 190]"
        tool_file = TOOLS_DIR / P2B_ACTIVE_TOOLS[fam]
        assert tool_file.exists(), f"Missing active tool {tool_file}"
        assert P2B_ACTIVE_TOOLS[fam] in P2B_TOOL_IO_SIGNATURES
        assert fam in P2B_DOMAIN_REF_SIGNATURES

    # 3. Domain conventions present in each new capsule (Q4-5 non-prompt knowledge)
    assert "extensive" in K_P.lower() and "nodata" in K_P.lower() and "bilinear" in K_P.lower()
    assert "pyogrio.list_layers" in K_V and "make_valid" in K_V and "unary_union" in K_V
    assert "W_cm / 100.0" in K_F and "zero_height_m" in K_F and "datum_to_egm2008.tif" in K_F
    assert "wse_local + datum_offset" in K_F and "8-connected" in K_F
    assert "Priority-Flood" in K_H and "Barnes et al. 2014" in K_H
    assert "float64" in K_H and "1e-3" in K_H and "ESRI/Whitebox" in K_H
    assert "sqrt(dx^2 + dy^2)" in K_H and "ESRI" in K_H and "1=E" in K_H and "flow_acc" in K_H
    assert "A10" in TOOL_ENCAPSULATION_NOTES["F"]["encapsulation_rationale"]
    assert "Jenson/pysheds" in TOOL_ENCAPSULATION_NOTES["H"]["convention_notes"]

    # 4. O4 hygiene: ZERO domain-rule spoilers leak into active or domain_ref pointers
    spoilers = (
        "W_cm", "100.0", "zero_height_m", "zero_datum", "EGM2008", "datum_offset",
        "8-connected", "Priority-Flood", "Barnes", "ESRI", "1=E", "128=NE",
        "sqrt(dx", "make_valid", "buffer(0)", "unary_union", "list_layers",
        "bilinear", "Resampling.sum", "-99999", "tp(t)", "00:00 UTC",
    )
    for fam, tname in P2B_ACTIVE_TOOLS.items():
        ptr = format_p2b_tool_pointer(["inspect_geo.py", tname], family=fam)
        assert f"/work/tools/{tname}" in ptr
        for sp in spoilers:
            assert sp.lower() not in ptr.lower(), f"O4 spoiler {sp!r} leaked into {fam} active pointer!"

        dref = format_p2b_tool_pointer(["inspect_geo.py", "domain_ref.py"], family=fam)
        assert P2B_DOMAIN_REF_SIGNATURES[fam] in dref
        for sp in spoilers:
            assert sp.lower() not in dref.lower(), f"O4 spoiler {sp!r} leaked into {fam} domain_ref pointer!"

    # 5. Placebo cue (Q4-7) & encapsulation metadata (Q4-5)
    assert PLACEBO_CUE == "Verify intermediate results before writing answer.json."
    ptr_cue = format_p2b_tool_pointer(["inspect_geo.py", "hydro_flow.py"], family="H", cue=PLACEBO_CUE)
    assert ptr_cue.endswith(PLACEBO_CUE + "\n")
    for fam, note in TOOL_ENCAPSULATION_NOTES.items():
        assert note["tool"] == P2B_ACTIVE_TOOLS[fam]
        assert note["auto_reads"] and note["requires_cli_args"] and note["downstream_left_to_agent"]
    print("test_p2b_capsules_and_o4_hygiene PASSED")


def test_conservative_resample_tool() -> None:
    tool = TOOLS_DIR / "conservative_resample.py"
    assert _run_py(tool, "--help").returncode == 0
    assert _run_py(tool, "resample", "--help").returncode == 0
    assert "SELFTEST OK" in _run_py(tool, "--selftest", ".").stdout
    assert "SELFTEST OK" in _run_py(tool, "selftest").stdout

    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        # 1. Synthetic EPSG:4326 -> EPSG:32633 250m with nodata border, NaN, and negative sentinel
        rng = np.random.default_rng(42)
        arr = rng.uniform(5.0, 120.0, size=(20, 24)).astype(np.float32)
        arr[0:2, :] = -99999.0
        arr[-2:, :] = np.nan
        arr[5, 5] = -5.0  # invalid negative count
        src_tr = from_origin(16.32, 48.24, 0.0008333333, 0.0008333333)
        src_p = root / "pop_100m.tif"
        with rasterio.open(
            src_p, "w", driver="GTiff", height=20, width=24, count=1,
            dtype="float32", crs="EPSG:4326", transform=src_tr, nodata=-99999.0,
        ) as ds:
            ds.write(arr, 1)

        valid_mask = np.isfinite(arr) & (arr >= 0.0) & (arr != -99999.0)
        expected_sum = float(arr[valid_mask].astype(np.float64).sum())

        # Target 250m UTM grid fully covering source
        tf = pyproj.Transformer.from_crs("EPSG:4326", "EPSG:32633", always_xy=True)
        b_l, b_b, b_r, b_t = rasterio.transform.array_bounds(20, 24, src_tr)
        xs, ys = tf.transform([b_l, b_r, b_l, b_r], [b_b, b_b, b_t, b_t])
        x0 = math.floor(min(xs) / 250.0) * 250.0 - 250.0
        y1 = math.ceil(max(ys) / 250.0) * 250.0 + 250.0
        w = int(math.ceil((max(xs) - x0) / 250.0)) + 1
        h = int(math.ceil((y1 - min(ys)) / 250.0)) + 1
        tgt_p = root / "target_250m.tif"
        with rasterio.open(
            tgt_p, "w", driver="GTiff", height=h, width=w, count=1,
            dtype="uint8", crs="EPSG:32633", transform=from_origin(x0, y1, 250.0, 250.0), nodata=0,
        ) as ds:
            ds.write(np.ones((h, w), dtype=np.uint8), 1)

        out_p = root / "out_grid.tif"
        res = _run_py(tool, "resample", "--src", str(src_p), "--target-grid", str(tgt_p), "--out", str(out_p))
        assert str(out_p) in res.stdout
        with rasterio.open(out_p) as ds:
            out_arr = ds.read(1)
            assert ds.shape == (h, w)
            assert pyproj.CRS.from_user_input(ds.crs) == pyproj.CRS.from_epsg(32633)
            got_sum = float(out_arr.sum())
            rel_err = abs(got_sum - expected_sum) / expected_sum
            assert rel_err < 1e-6, f"Mass conservation violated: rel_err={rel_err:.3e}"
            assert np.all(out_arr >= 0.0)

        # 2. --crs + --res mode (auto bounds)
        out_crs = root / "out_crs.tif"
        _run_py(tool, "resample", "--src", str(src_p), "--crs", "EPSG:32633", "--res", "300", "--out", str(out_crs))
        with rasterio.open(out_crs) as ds:
            got_sum2 = float(ds.read(1).sum())
            assert abs(got_sum2 - expected_sum) / expected_sum < 1e-6

        # 3. Real Vienna WorldPop 50x50 window check (if cache present)
        real_pop = CACHE_VIENNA / "pop_100m.tif"
        if real_pop.exists():
            with rasterio.open(real_pop) as src:
                win = Window(30, 30, 50, 50)
                sub = src.read(1, window=win).astype(np.float32)
                sub[0:3, :] = -99999.0
                prof = src.profile.copy()
                prof.update(height=50, width=50, transform=src.window_transform(win), dtype="float32", nodata=-99999.0)
                vp = root / "vie_sub.tif"
                with rasterio.open(vp, "w", **prof) as dst:
                    dst.write(sub, 1)
            vout = root / "vie_300m.tif"
            _run_py(tool, "resample", "--src", str(vp), "--crs", "EPSG:32633", "--res", "300", "--out", str(vout))
            v_valid = np.isfinite(sub) & (sub >= 0.0) & (sub != -99999.0)
            exp_v = float(sub[v_valid].astype(np.float64).sum())
            with rasterio.open(vout) as ds:
                got_v = float(ds.read(1).sum())
            assert abs(got_v - exp_v) / max(exp_v, 1.0) < 1e-6

        # 4. Fail-closed rc=2 checks
        assert _run_py(tool, "resample", "--src", str(root / "missing.tif"), "--crs", "EPSG:32633", "--res", "250", "--out", str(root / "x.tif"), check=False).returncode == 2
        assert _run_py(tool, "resample", "--src", str(src_p), "--target-grid", str(tgt_p), "--crs", "EPSG:32633", "--res", "250", "--out", str(root / "x.tif"), check=False).returncode == 2
        assert _run_py(tool, "resample", "--src", str(src_p), "--crs", "EPSG:32633", "--res", "-50", "--out", str(root / "x.tif"), check=False).returncode == 2
        # Missing CRS on source raster
        nocrs = root / "nocrs.tif"
        with rasterio.open(nocrs, "w", driver="GTiff", height=4, width=4, count=1, dtype="float32", transform=from_origin(0, 4, 1, 1)) as ds:
            ds.write(np.ones((4, 4), dtype=np.float32), 1)
        assert _run_py(tool, "resample", "--src", str(nocrs), "--crs", "EPSG:32633", "--res", "100", "--out", str(root / "x.tif"), check=False).returncode == 2
        # Non-overlapping target bounds
        assert _run_py(tool, "resample", "--src", str(src_p), "--crs", "EPSG:32633", "--res", "250", "--bounds", "100000", "100000", "101000", "101000", "--out", str(root / "x.tif"), check=False).returncode == 2

        _assert_no_answer_json(root)

        # 5. O5/O6 opaque-pack verification
        op_src = pack_tool_file(tool)
        assert "Sutherland" not in op_src
        op_path = root / "conservative_resample_opaque.py"
        op_path.write_text(op_src, encoding="utf-8")
        assert _run_py(op_path, "--help").returncode == 0
        assert "SELFTEST OK" in _run_py(op_path, "--selftest", ".").stdout
    print("test_conservative_resample_tool PASSED")


def test_vector_clean_tool() -> None:
    tool = TOOLS_DIR / "vector_clean.py"
    assert _run_py(tool, "--help").returncode == 0
    assert _run_py(tool, "clean", "--help").returncode == 0
    assert "SELFTEST OK" in _run_py(tool, "--selftest", ".").stdout
    assert "SELFTEST OK" in _run_py(tool, "selftest").stdout

    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        gpkg = root / "multi.gpkg"

        # Layer 1 (EPSG:32633): bow-tie (5000 m^2) + square A (10000 m^2) + degenerate line
        bowtie = Polygon([(500000, 5340000), (500100, 5340100), (500100, 5340000), (500000, 5340100), (500000, 5340000)])
        assert not bowtie.is_valid
        sq_a = Polygon([(500200, 5340000), (500300, 5340000), (500300, 5340100), (500200, 5340100), (500200, 5340000)])
        sliver = LineString([(500000, 5340200), (500050, 5340200)])
        g1 = gpd.GeoDataFrame(
            {"pid": ["B1", "A1", "L1"], "grp": ["g1", "g1", "g1"]},
            geometry=[bowtie, sq_a, sliver],
            crs="EPSG:32633",
        )
        # Layer 2 (EPSG:4326): square B overlapping sq_a by 5000 m^2 (union = 15000 m^2)
        sq_b = Polygon([(500250, 5340000), (500350, 5340000), (500350, 5340100), (500250, 5340100), (500250, 5340000)])
        g2 = gpd.GeoDataFrame({"pid": ["B2"], "grp": ["g1"]}, geometry=[sq_b], crs="EPSG:32633").to_crs("EPSG:4326")

        # Layer 3 (EPSG:3857): separate square C with self-touching zero-area spike (10000 m^2)
        spike_poly = Polygon([
            (500500, 5340000),
            (500600, 5340000),
            (500620, 5340000),  # outward spike tip
            (500600, 5340000),  # back to vertex -> invalid self-touch!
            (500600, 5340100),
            (500500, 5340100),
            (500500, 5340000),
        ])
        assert not spike_poly.is_valid
        g3 = gpd.GeoDataFrame({"pid": ["C1"], "grp": ["g2"]}, geometry=[spike_poly], crs="EPSG:32633").to_crs("EPSG:3857")

        # Non-spatial registry table
        reg = gpd.GeoDataFrame({"meta": ["info"]}, geometry=[None])

        g1.to_file(gpkg, layer="parks_east", driver="GPKG")
        reg.to_file(gpkg, layer="cadastre_meta", driver="GPKG")
        g2.to_file(gpkg, layer="parks_west", driver="GPKG")
        g3.to_file(gpkg, layer="parks_north", driver="GPKG")

        # 1. Default clean (all 3 spatial layers, dissolved globally)
        out1 = root / "cleaned.gpkg"
        res = _run_py(tool, "clean", "--input", str(gpkg), "--target-crs", "EPSG:32633", "--out", str(out1))
        assert str(out1) in res.stdout
        sum_p = Path(f"{out1}.summary.json")
        assert sum_p.exists()
        summary = json.loads(sum_p.read_text(encoding="utf-8"))
        assert summary["non_spatial_layers_skipped"] == ["cadastre_meta"]
        assert len(summary["selected_layers"]) == 3
        # Expected dissolved area: bowtie(5000) + union(sq_a,sq_b)(15000) + spike_poly(10000) = 30000 m^2
        assert abs(summary["dissolved_area_m2"] - 30000.0) < 10.0, f"Bad dissolved area: {summary}"
        assert summary["overlap_removed_m2"] > 4900.0

        layers_out = [str(r[0]) for r in pyogrio.list_layers(str(out1))]
        assert layers_out == ["cleaned_dissolved", "cleaned_features"]
        d_gdf = gpd.read_file(out1)  # default layer 0 = cleaned_dissolved
        assert len(d_gdf) == 1 and d_gdf.geometry.iloc[0].is_valid
        f_gdf = gpd.read_file(out1, layer="cleaned_features")
        assert len(f_gdf) == 4  # sliver dropped, 4 valid polygons kept
        assert set(f_gdf["_source_layer"]) == {"parks_east", "parks_west", "parks_north"}

        # 2. --dissolve-by grp -> 2 groups (g1=20000, g2=10000)
        out2 = root / "cleaned_grp.gpkg"
        _run_py(tool, "clean", "--input", str(gpkg), "--target-crs", "EPSG:32633", "--out", str(out2), "--dissolve-by", "grp")
        dg = gpd.read_file(out2, layer="cleaned_dissolved").set_index("grp")
        assert len(dg) == 2
        assert abs(float(dg.loc["g1", "area_m2"]) - 20000.0) < 10.0
        assert abs(float(dg.loc["g2", "area_m2"]) - 10000.0) < 10.0

        # 3. --layers subset
        out3 = root / "cleaned_sub.gpkg"
        _run_py(tool, "clean", "--input", str(gpkg), "--target-crs", "EPSG:32633", "--out", str(out3), "--layers", "parks_north")
        ds3 = gpd.read_file(out3)
        assert abs(float(ds3.geometry.area.sum()) - 10000.0) < 10.0

        # 4. Fail-closed rc=2 checks
        assert _run_py(tool, "clean", "--input", str(root / "missing.gpkg"), "--target-crs", "EPSG:32633", "--out", str(root / "x.gpkg"), check=False).returncode == 2
        assert _run_py(tool, "clean", "--input", str(gpkg), "--target-crs", "NOT_A_CRS", "--out", str(root / "x.gpkg"), check=False).returncode == 2
        assert _run_py(tool, "clean", "--input", str(gpkg), "--target-crs", "EPSG:4326", "--out", str(root / "x.gpkg"), check=False).returncode == 2
        assert _run_py(tool, "clean", "--input", str(gpkg), "--target-crs", "EPSG:32633", "--out", str(root / "x.gpkg"), "--layers", "nonexistent", check=False).returncode == 2
        assert _run_py(tool, "clean", "--input", str(gpkg), "--target-crs", "EPSG:32633", "--out", str(root / "x.gpkg"), "--dissolve-by", "no_such_col", check=False).returncode == 2
        # Spatial layer missing CRS
        bad_gpkg = root / "nocrs.gpkg"
        gpd.GeoDataFrame({"id": [1]}, geometry=[sq_a]).to_file(bad_gpkg, layer="no_crs", driver="GPKG")
        assert _run_py(tool, "clean", "--input", str(bad_gpkg), "--target-crs", "EPSG:32633", "--out", str(root / "x.gpkg"), check=False).returncode == 2

        _assert_no_answer_json(root)
    print("test_vector_clean_tool PASSED")


def test_gauge_datum_tool() -> None:
    tool = TOOLS_DIR / "gauge_datum.py"
    assert _run_py(tool, "--help").returncode == 0
    assert _run_py(tool, "inundate", "--help").returncode == 0
    assert "SELFTEST OK" in _run_py(tool, "--selftest", ".").stdout
    assert "SELFTEST OK" in _run_py(tool, "selftest").stdout

    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        H, W = 24, 24
        cell = 30.0
        tr = from_origin(500000.0, 5340000.0, cell, cell)

        # River along row 12 sloping East from bed=104 (col 0) to bed=100 (col 23).
        # Connected diagonal corner pocket at (10, 10) touching (11, 11) via diagonal corner ONLY (tests 8-conn vs 4-conn!).
        # Disconnected behind-levee polder at rows 1..4 (elev=95) separated by levee at rows 5..7 (elev=120).
        dem = np.full((H, W), 120.0, dtype=np.float32)
        for c in range(W):
            bed = 104.0 - 4.0 * (c / (W - 1))
            dem[11:14, c] = bed  # 3-row channel + immediate bank
        dem[10, 10] = 100.0      # diagonal-only neighbor of (11, 11) if (10,11) & (11,10) are high
        dem[10, 11] = 120.0
        dem[11, 10] = 120.0
        dem[1:5, 2:22] = 95.0    # low behind-levee polder (80 cells), disconnected!

        p_dem = root / "dem_30m.tif"
        with rasterio.open(
            p_dem, "w", driver="GTiff", height=H, width=W, count=1,
            dtype="float32", crs="EPSG:32633", transform=tr, nodata=-9999.0,
        ) as ds:
            ds.write(dem, 1)

        # Negative datum shift = -1.25 m across scene (tests exact signed addition!)
        tf_ll = pyproj.Transformer.from_crs("EPSG:32633", "EPSG:4326", always_xy=True)
        b_l, b_b, b_r, b_t = rasterio.transform.array_bounds(H, W, tr)
        lons, lats = tf_ll.transform([b_l, b_r, b_l, b_r], [b_b, b_b, b_t, b_t])
        gtr = from_bounds(min(lons) - 0.05, min(lats) - 0.05, max(lons) + 0.05, max(lats) + 0.05, 10, 10)
        p_dat = root / "datum_to_egm2008.tif"
        with rasterio.open(
            p_dat, "w", driver="GTiff", height=10, width=10, count=1,
            dtype="float32", crs="EPSG:4326", transform=gtr, nodata=-9999.0,
        ) as ds:
            ds.write(np.full((10, 10), -1.25, dtype=np.float32), 1)

        # River centerline + explicit river_vertices
        pts_m = [rasterio.transform.xy(tr, 12, c, offset="center") for c in range(W)]
        rkms = [round((c * cell) / 1000.0, 6) for c in range(W)]
        p_riv = root / "river_centerline.geojson"
        gpd.GeoDataFrame([{"river_id": "R1", "start_km": 0.0}], geometry=[LineString(pts_m)], crs="EPSG:32633").to_crs("EPSG:4326").to_file(p_riv, driver="GeoJSON")
        p_rv = root / "river_vertices.geojson"
        gpd.GeoDataFrame({"vertex_idx": list(range(W)), "river_km": rkms}, geometry=[Point(xy) for xy in pts_m], crs="EPSG:32633").to_crs("EPSG:4326").to_file(p_rv, driver="GeoJSON")

        # 3 gauges (col 1, col 12, col 22): target true wse_egm2008 = bed + 2.0 m
        # With datum_offset = -1.25 m and W_cm = 300 (3.0 m): zero_height_m = (bed + 2.0) - (-1.25) - 3.0 = bed + 0.25
        p_gau = root / "gauges.csv"
        g_rows = []
        for gi, col_i in enumerate((1, 12, 22), 1):
            bed = 104.0 - 4.0 * (col_i / (W - 1))
            gx, gy = pts_m[col_i]
            glon, glat = tf_ll.transform(gx, gy)
            g_rows.append({
                "gauge_id": f"G{gi:02d}",
                "river_km": rkms[col_i],
                "lon": round(glon, 6),
                "lat": round(glat, 6),
                "zero_height_m": round(bed + 0.25, 4),
                "zero_datum": "EPSG:7837",
                "W_cm": 300,
            })
        with p_gau.open("w", encoding="utf-8", newline="") as fh:
            w_csv = csv.DictWriter(fh, fieldnames=["gauge_id", "river_km", "lon", "lat", "zero_height_m", "zero_datum", "W_cm"])
            w_csv.writeheader()
            w_csv.writerows(g_rows)

        out1 = root / "out_auto_rv"
        out2 = root / "out_explicit_rv"
        r1 = _run_py(tool, "inundate", "--dem", str(p_dem), "--datum-shift", str(p_dat), "--gauges", str(p_gau), "--river", str(p_riv), "--out-dir", str(out1))
        assert "wse_egm2008.tif" in r1.stdout and "flood_mask_8conn.tif" in r1.stdout and "gauges_egm2008.csv" in r1.stdout
        _run_py(tool, "inundate", "--dem", str(p_dem), "--datum-shift", str(p_dat), "--gauges", str(p_gau), "--river", str(p_riv), "--river-vertices", str(p_rv), "--out-dir", str(out2))

        # O2 contract: exact 3 intermediate artifacts only
        assert sorted(p.name for p in out1.iterdir()) == ["flood_mask_8conn.tif", "gauges_egm2008.csv", "wse_egm2008.tif"]

        # Verify gauge conversion math
        conv = list(csv.DictReader((out1 / "gauges_egm2008.csv").open()))
        for row, col_i in zip(conv, (1, 12, 22)):
            bed = 104.0 - 4.0 * (col_i / (W - 1))
            assert abs(float(row["datum_offset_m"]) - (-1.25)) < 1e-4
            assert abs(float(row["wse_egm2008_m"]) - (bed + 2.0)) < 1e-3

        # Verify 8-connected diagonal pocket flooded AND behind-levee polder excluded
        with rasterio.open(out1 / "flood_mask_8conn.tif") as d1, rasterio.open(out2 / "flood_mask_8conn.tif") as d2:
            m1, m2 = d1.read(1), d2.read(1)
            assert np.array_equal(m1, m2)
            assert set(np.unique(m1).tolist()).issubset({0, 1})
            assert int(m1[10, 10]) == 1, "Diagonal 8-connected cell (10,10) must be flooded!"
            assert int(m1[1:5, 2:22].sum()) == 0, "Behind-levee polder must NOT be flooded!"
            assert int(m1[12, :].sum()) == W

        # Fail-closed rc=2 checks
        # 1. Geographic DEM
        geo_dem = root / "geo_dem.tif"
        with rasterio.open(geo_dem, "w", driver="GTiff", height=4, width=4, count=1, dtype="float32", crs="EPSG:4326", transform=from_origin(16, 48, 0.01, 0.01)) as ds:
            ds.write(np.full((4, 4), 100.0, dtype=np.float32), 1)
        assert _run_py(tool, "inundate", "--dem", str(geo_dem), "--datum-shift", str(p_dat), "--gauges", str(p_gau), "--river", str(p_riv), "--out-dir", str(root / "bad1"), check=False).returncode == 2
        # 2. Missing required column in gauges CSV
        bad_csv = root / "bad_gauges.csv"
        bad_csv.write_text("gauge_id,river_km,lon,lat\nG1,0.0,16.0,48.0\n", encoding="utf-8")
        assert _run_py(tool, "inundate", "--dem", str(p_dem), "--datum-shift", str(p_dat), "--gauges", str(bad_csv), "--river", str(p_riv), "--out-dir", str(root / "bad2"), check=False).returncode == 2
        # 3. Gauge outside datum-shift bounds
        oob_csv = root / "oob_gauges.csv"
        oob_csv.write_text(
            "gauge_id,river_km,lon,lat,zero_height_m,zero_datum,W_cm\n"
            "G1,0.0,0.0,0.0,100.0,EPSG:7837,250\n",
            encoding="utf-8",
        )
        assert _run_py(tool, "inundate", "--dem", str(p_dem), "--datum-shift", str(p_dat), "--gauges", str(oob_csv), "--river", str(p_riv), "--out-dir", str(root / "bad3"), check=False).returncode == 2

        _assert_no_answer_json(root)
    print("test_gauge_datum_tool PASSED")


def test_hydro_flow_tool() -> None:
    tool = TOOLS_DIR / "hydro_flow.py"
    assert _run_py(tool, "--help").returncode == 0
    assert _run_py(tool, "route", "--help").returncode == 0
    assert "SELFTEST OK" in _run_py(tool, "--selftest", ".").stdout
    assert "SELFTEST OK" in _run_py(tool, "selftest").stdout

    code_to_drc = {code: (dr, dc) for dr, dc, code in D8_OFFSETS}

    def _verify_hydro_invariants(out_dir: Path, valid_mask: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        assert sorted(p.name for p in out_dir.iterdir()) == ["filled_dem.tif", "flow_acc.tif", "flow_dir_d8.tif"]
        with rasterio.open(out_dir / "filled_dem.tif") as f_ds:
            filled = f_ds.read(1)
            assert f_ds.dtypes[0] == "float64"
        with rasterio.open(out_dir / "flow_dir_d8.tif") as d_ds:
            fdir = d_ds.read(1)
            assert d_ds.dtypes[0] == "uint8"
        with rasterio.open(out_dir / "flow_acc.tif") as a_ds:
            facc = a_ds.read(1)
            assert a_ds.dtypes[0] == "int32"

        h, w = valid_mask.shape
        allowed_codes = {0, 1, 2, 4, 8, 16, 32, 64, 128}
        assert set(np.unique(fdir).tolist()).issubset(allowed_codes)
        assert np.all(fdir[~valid_mask] == 0)
        assert np.all(facc[~valid_mask] == 0)
        assert np.all(facc[valid_mask] >= 1)

        # Every valid cell must trace to a 0-outlet in <= valid_count steps (cycle-freedom!)
        # And filled elevation must strictly decrease along every directed edge!
        total_valid = int(valid_mask.sum())
        outlets_mask = valid_mask & (fdir == 0)
        assert int(facc[outlets_mask].sum()) == total_valid, (
            f"Flow accumulation conservation failed: outlets sum={int(facc[outlets_mask].sum())} != {total_valid}"
        )

        # Verify strict downhill & cycle freedom on every valid cell
        for r in range(h):
            for c in range(w):
                if not valid_mask[r, c]:
                    continue
                code = int(fdir[r, c])
                if code != 0:
                    dr, dc = code_to_drc[code]
                    nr, nc = r + dr, c + dc
                    assert 0 <= nr < h and 0 <= nc < w and valid_mask[nr, nc]
                    assert filled[nr, nc] < filled[r, c], (
                        f"Non-downhill D8 edge ({r},{c})->{nr},{nc}: {filled[r,c]} -> {filled[nr,nc]}"
                    )
        return filled, fdir, facc

    with tempfile.TemporaryDirectory() as td:
        root = Path(td)

        # 1. Multi-cell depression + flat plateau + interior nodata hole
        H, W = 15, 15
        rr, cc = np.indices((H, W))
        dem = (300.0 - 2.0 * cc + 4.0 * np.abs(rr - 7)).astype(np.float32)
        # 5x5 deep interior depression bowl
        dem[5:10, 4:9] = 240.0
        # Flat plateau
        dem[2:5, 2:5] = 310.0
        # Interior nodata hole
        dem[12, 3] = -9999.0
        p1 = root / "bowl_dem.tif"
        with rasterio.open(
            p1, "w", driver="GTiff", height=H, width=W, count=1,
            dtype="float32", crs="EPSG:32633", transform=from_origin(500000.0, 5340000.0, 30.0, 30.0), nodata=-9999.0,
        ) as ds:
            ds.write(dem, 1)
        out1 = root / "out1"
        res1 = _run_py(tool, "route", "--dem", str(p1), "--out-dir", str(out1))
        assert "filled_dem.tif" in res1.stdout and "flow_dir_d8.tif" in res1.stdout and "flow_acc.tif" in res1.stdout
        filled1, fdir1, facc1 = _verify_hydro_invariants(out1, dem != -9999.0)
        # No interior pit in the 5x5 bowl
        assert np.all(fdir1[5:10, 4:9] != 0)
        assert np.all(filled1[5:10, 4:9] >= 240.0)

        # 2. Projected spacing test (dx=30m, dy=60m) + deterministic CW tie-break from East
        # Center cell (1,1) = 100m; East (1,2) = 90m (slope = 10/30 = 0.333);
        # South (2,1) = 85m (dz=15 > 10, but slope = 15/60 = 0.25 < 0.333!).
        # Naive pixel-step D8 would pick South (4); projected-distance D8 MUST pick East (1)!
        dem_rect = np.full((3, 3), 120.0, dtype=np.float32)
        dem_rect[1, 1] = 100.0
        dem_rect[1, 2] = 90.0   # E: dz=10, dx=30 -> slope=0.3333
        dem_rect[2, 1] = 85.0   # S: dz=15, dy=60 -> slope=0.2500
        p_rect = root / "rect_dem.tif"
        with rasterio.open(
            p_rect, "w", driver="GTiff", height=3, width=3, count=1,
            dtype="float32", crs="EPSG:32633", transform=from_origin(500000.0, 5340000.0, 30.0, 60.0), nodata=-9999.0,
        ) as ds:
            ds.write(dem_rect, 1)
        out_rect = root / "out_rect"
        _run_py(tool, "route", "--dem", str(p_rect), "--out-dir", str(out_rect))
        _, fdir_r, _ = _verify_hydro_invariants(out_rect, np.ones((3, 3), dtype=bool))
        assert int(fdir_r[1, 1]) == 1, f"Projected spacing failed: expected E(1), got {int(fdir_r[1, 1])}"

        # Deterministic CW-from-East tie-break: symmetric 4 cardinal drops of 10m on 30x30 grid -> E(1) wins!
        dem_tie = np.full((3, 3), 100.0, dtype=np.float32)
        dem_tie[1, 1] = 110.0
        p_tie = root / "tie_dem.tif"
        with rasterio.open(
            p_tie, "w", driver="GTiff", height=3, width=3, count=1,
            dtype="float32", crs="EPSG:32633", transform=from_origin(500000.0, 5340000.0, 30.0, 30.0), nodata=-9999.0,
        ) as ds:
            ds.write(dem_tie, 1)
        out_tie = root / "out_tie"
        _run_py(tool, "route", "--dem", str(p_tie), "--out-dir", str(out_tie))
        _, fdir_t, _ = _verify_hydro_invariants(out_tie, np.ones((3, 3), dtype=bool))
        assert int(fdir_t[1, 1]) == 1, f"CW-from-East tie-break failed: expected 1, got {int(fdir_t[1, 1])}"

        # 3. Real 96x96 UTM DEM window from Vienna cache + speed & full DAG verification
        real_dem = CACHE_VIENNA / "dem_30m.tif"
        if real_dem.exists():
            with rasterio.open(real_dem) as src:
                win = Window(40, 40, 120, 120)
                raw = src.read(1, window=win).astype(np.float32)
                wtr = src.window_transform(win)
                bl, bb, br, bt = rasterio.transform.array_bounds(120, 120, wtr)
                tf = pyproj.Transformer.from_crs(src.crs, "EPSG:32633", always_xy=True)
                cx, cy = tf.transform(0.5 * (bl + br), 0.5 * (bb + bt))
                dst_tr = from_origin(math.floor(cx / 30.0) * 30.0 - 48 * 30.0, math.ceil(cy / 30.0) * 30.0 + 48 * 30.0, 30.0, 30.0)
                arr96 = np.full((96, 96), np.nan, dtype=np.float32)
                reproject(
                    source=raw, destination=arr96,
                    src_transform=wtr, src_crs=src.crs, src_nodata=src.nodata,
                    dst_transform=dst_tr, dst_crs="EPSG:32633", dst_nodata=np.nan,
                    resampling=Resampling.bilinear,
                )
                arr96 = np.where(np.isnan(arr96), float(np.nanmedian(arr96)), arr96)
                # Inject 5 valley depressions
                for rr_p, cc_p in ((20, 30), (45, 50), (60, 40), (70, 70), (30, 65)):
                    arr96[rr_p - 1:rr_p + 2, cc_p - 1:cc_p + 2] -= 8.0
                p96 = root / "vie_96.tif"
                with rasterio.open(
                    p96, "w", driver="GTiff", height=96, width=96, count=1,
                    dtype="float32", crs="EPSG:32633", transform=dst_tr, nodata=-9999.0,
                ) as dst:
                    dst.write(arr96, 1)
            out96 = root / "out96"
            t0 = time.monotonic()
            _run_py(tool, "route", "--dem", str(p96), "--out-dir", str(out96))
            dt = time.monotonic() - t0
            assert dt < 5.0, f"96x96 Priority-Flood+D8 too slow: {dt:.2f}s"
            _verify_hydro_invariants(out96, np.ones((96, 96), dtype=bool))

        # 4. B4 Vienna-elevation (~350m) float64 vs float32 Priority-Flood (eps=1e-3) exact agreement
        assert abs(PRIORITY_FLOOD_EPS - 1e-3) < 1e-12
        rr_v, cc_v = np.indices((21, 21))
        dem_vie = (355.0 - 0.5 * cc_v + 1.2 * np.abs(rr_v - 10)).astype(np.float32)
        dem_vie[8:13, 6:12] = 342.0  # multi-cell valley depression at ~350 m elevation
        valid_vie = np.ones((21, 21), dtype=bool)
        p_vie = root / "vie_350m.tif"
        with rasterio.open(
            p_vie, "w", driver="GTiff", height=21, width=21, count=1,
            dtype="float32", crs="EPSG:32633", transform=from_origin(500000.0, 5340000.0, 30.0, 30.0), nodata=-9999.0,
        ) as ds:
            ds.write(dem_vie, 1)
        out_vie = root / "out_vie_350m"
        _run_py(tool, "route", "--dem", str(p_vie), "--out-dir", str(out_vie))
        filled_f64, fdir_f64, facc_f64 = _verify_hydro_invariants(out_vie, valid_vie)

        # Simulate a faithful in-loop float32 Priority-Flood+eps (eps=1e-3 m) agent at ~350 m elevation
        import heapq as _hq
        f32_filled = np.full(dem_vie.shape, np.nan, dtype=np.float32)
        f32_closed = np.zeros(dem_vie.shape, dtype=bool)
        f32_heap: list[tuple[np.float32, int, int]] = []
        hv, wv = dem_vie.shape
        for r_i in range(hv):
            for c_i in range(wv):
                if r_i in (0, hv - 1) or c_i in (0, wv - 1):
                    f32_closed[r_i, c_i] = True
                    f32_filled[r_i, c_i] = dem_vie[r_i, c_i]
                    f32_heap.append((dem_vie[r_i, c_i], r_i, c_i))
        _hq.heapify(f32_heap)
        eps32 = np.float32(1e-3)
        while f32_heap:
            z32, r_i, c_i = _hq.heappop(f32_heap)
            for dr, dc, _ in D8_OFFSETS:
                nr, nc = r_i + dr, c_i + dc
                if 0 <= nr < hv and 0 <= nc < wv and not f32_closed[nr, nc]:
                    f32_closed[nr, nc] = True
                    zv32 = dem_vie[nr, nc]
                    zn32 = np.float32(z32 + eps32) if zv32 <= z32 else zv32
                    f32_filled[nr, nc] = zn32
                    _hq.heappush(f32_heap, (zn32, nr, nc))
        fdir_f32 = compute_d8_flow_dir(f32_filled.astype(np.float64), valid_vie, dx=30.0, dy=30.0)
        facc_f32 = compute_flow_accumulation(fdir_f32, valid_vie)
        assert np.array_equal(fdir_f64, fdir_f32), "float32 vs float64 D8 flow_dir diverged at 350 m with eps=1e-3!"
        assert np.array_equal(facc_f64, facc_f32), "float32 vs float64 flow_acc diverged at 350 m with eps=1e-3!"
        assert int(facc_f64[10, 20]) == 21 * 21

        # 5. Fail-closed rc=2 checks
        assert _run_py(tool, "route", "--dem", str(root / "missing.tif"), "--out-dir", str(root / "b1"), check=False).returncode == 2
        # Geographic CRS rejected
        geo_p = root / "geo.tif"
        with rasterio.open(geo_p, "w", driver="GTiff", height=5, width=5, count=1, dtype="float32", crs="EPSG:4326", transform=from_origin(16, 48, 0.001, 0.001)) as ds:
            ds.write(np.full((5, 5), 100.0, dtype=np.float32), 1)
        assert _run_py(tool, "route", "--dem", str(geo_p), "--out-dir", str(root / "b2"), check=False).returncode == 2
        # Missing CRS rejected
        nc_p = root / "nocrs.tif"
        with rasterio.open(nc_p, "w", driver="GTiff", height=5, width=5, count=1, dtype="float32", transform=from_origin(0, 5, 1, 1)) as ds:
            ds.write(np.full((5, 5), 100.0, dtype=np.float32), 1)
        assert _run_py(tool, "route", "--dem", str(nc_p), "--out-dir", str(root / "b3"), check=False).returncode == 2
        # Rotated transform rejected
        rot_p = root / "rot.tif"
        rot_tr = Affine(30.0, 5.0, 500000.0, -5.0, -30.0, 5340000.0)
        with rasterio.open(rot_p, "w", driver="GTiff", height=5, width=5, count=1, dtype="float32", crs="EPSG:32633", transform=rot_tr) as ds:
            ds.write(np.full((5, 5), 100.0, dtype=np.float32), 1)
        assert _run_py(tool, "route", "--dem", str(rot_p), "--out-dir", str(root / "b4"), check=False).returncode == 2

        _assert_no_answer_json(root)
    print("test_hydro_flow_tool PASSED")


if __name__ == "__main__":
    test_p2b_capsules_and_o4_hygiene()
    test_conservative_resample_tool()
    test_vector_clean_tool()
    test_gauge_datum_tool()
    test_hydro_flow_tool()
    print("ALL P2B TOOL TESTS PASSED!")

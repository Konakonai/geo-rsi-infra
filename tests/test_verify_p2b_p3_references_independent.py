#!/usr/bin/env python3
"""Unit & clean-checkout verification tests for `scripts/verify_p2b_p3_references_independent.py`.

Runs cleanly in plain host `python3 -B` (pure stdlib, zero untracked `benchmarks/rq2_p2b_*`
or `benchmarks/rq2_p3_*` directories required), AND when GIS/scientific libraries
(`numpy`, `rasterio`, `geopandas`, `shapely`, `pyproj`, `netCDF4`, `scipy`) are installed
(e.g., inside `localhost/geo-rsi-sandbox:v1`), also executes synthetic end-to-end fixtures
for ALL 8 independent clean-room solvers (`N4`, `P`, `V`, `F`, `H`, `R`, `N` +/- turn
restrictions, `S`).
"""

from __future__ import annotations

import datetime as dt
import hashlib
import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path
from zoneinfo import ZoneInfo

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(REPO_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "scripts"))

import verify_p2b_p3_references_independent as vref  # noqa: E402

_HAS_GIS_STACK = all(
    importlib.util.find_spec(mod) is not None
    for mod in ("numpy", "rasterio", "geopandas", "shapely", "pyproj", "netCDF4", "scipy")
)


class TestZeroSharedCodeAndHygieneGuards(unittest.TestCase):
    def test_ast_guard_passes_on_real_verifier_script(self) -> None:
        script_path = REPO_ROOT / "scripts/verify_p2b_p3_references_independent.py"
        res = vref.audit_source_ast_zero_forbidden_imports(script_path)
        self.assertTrue(res["ast_audit_passed"])
        self.assertEqual(res["violations"], [])

    def test_ast_guard_fails_closed_on_all_forbidden_imports(self) -> None:
        bad_snippets = [
            "import tools_rq2\n",
            "import tools_rq2.deaccumulate\n",
            "from tools_rq2 import hydro_flow\n",
            "from benchmarks.gen_p2b_families import priority_flood_fill\n",
            "from benchmarks.gen_p3_eval import P3_N_ACCESS_CONVENTION_BLOCK\n",
            "import benchmarks.gen_rq2_rns\n",
            "from benchmarks import gen_foo_bar\n",
            "def f():\n    import gauge_datum\n",
            "def g():\n    from conservative_resample import resample\n",
            "import vector_clean\n",
            "import radiometry\n",
            "import osm_graph\n",
            "import gtfs_service\n",
            "import rq2_runner\n",
            "from eval_kernel import run\n",
        ]
        with tempfile.TemporaryDirectory() as td:
            for idx, code in enumerate(bad_snippets):
                p = Path(td) / f"bad_{idx}.py"
                p.write_text(code, encoding="utf-8")
                with self.assertRaises(AssertionError, msg=f"Failed to reject: {code!r}"):
                    vref.audit_source_ast_zero_forbidden_imports(p)

    def test_runtime_sys_modules_guard_clean_and_detects_injection(self) -> None:
        res = vref.assert_runtime_sys_modules_clean()
        self.assertTrue(res["runtime_sys_modules_clean"])
        self.assertEqual(res["violations"], [])

        # Simulate a forbidden module appearing in sys.modules and confirm fail-closed detection
        fake_key = "tools_rq2._synthetic_guard_probe"
        sys.modules[fake_key] = object()  # type: ignore[assignment]
        try:
            with self.assertRaises(AssertionError):
                vref.assert_runtime_sys_modules_clean()
        finally:
            sys.modules.pop(fake_key, None)

    def test_sanitization_guard_rejects_host_paths_and_secrets(self) -> None:
        vref.assert_sanitized({"ok": "benchmarks/rq2_p3_eval", "n": 348})
        for bad in (
            {"path": "/home/alice/repo"},
            {"tmp": "/tmp/scratch/out.json"},
            {"nix": "/nix/store/abcd1234-python3"},
            {"tok": "sk-abc123456"},
            {"key": "api_key=secret"},
        ):
            with self.assertRaises(ValueError, msg=f"Failed to reject: {bad!r}"):
                vref.assert_sanitized(bad)

    def test_report_sha256_roundtrip_and_tamper_detection(self) -> None:
        rep = vref.finalize_report({"schema_version": "test", "count": 348})
        self.assertTrue(vref.verify_report_sha256(rep))
        tampered = {**rep, "count": 347}
        self.assertFalse(vref.verify_report_sha256(tampered))


class TestPureStdlibCleanRoomHelpers(unittest.TestCase):
    def test_detect_ecmwf_product_from_nc(self) -> None:
        self.assertEqual(
            vref._detect_ecmwf_product_from_nc({"title": "ERA5-Land hourly data from 1950 to present"}),
            "era5-land",
        )
        self.assertEqual(
            vref._detect_ecmwf_product_from_nc({"title": "ERA5 hourly data on single levels"}),
            "era5",
        )
        with self.assertRaises(ValueError):
            vref._detect_ecmwf_product_from_nc({"title": "Unknown reanalysis"})

    def test_utm_epsg_from_lonlat(self) -> None:
        self.assertEqual(vref._utm_epsg_from_lonlat(16.37, 48.21), "EPSG:32633")   # Vienna
        self.assertEqual(vref._utm_epsg_from_lonlat(13.40, 52.52), "EPSG:32633")   # Berlin
        self.assertEqual(vref._utm_epsg_from_lonlat(24.94, 60.17), "EPSG:32635")   # Helsinki
        self.assertEqual(vref._utm_epsg_from_lonlat(144.96, -37.81), "EPSG:32755") # Melbourne

    def test_s2_and_landsat_xml_parsers(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            s2_xml = Path(td) / "MTD_MSIL2A.xml"
            s2_xml.write_text(
                """<?xml version="1.0" encoding="UTF-8"?>
<n1:Level-2A_User_Product xmlns:n1="https://psd-14.sentinel2.eo.esa.int/PSD/User_Product_Level-2A.xsd">
  <n1:General_Info>
    <Product_Info>
      <PRODUCT_START_TIME>2021-07-12T10:10:21Z</PRODUCT_START_TIME>
      <GENERATION_TIME>2024-03-14T08:00:00Z</GENERATION_TIME>
      <Datatake datatakeIdentifier="DT_TEST_01">
        <DATATAKE_SENSING_START>2021-07-12T10:10:21Z</DATATAKE_SENSING_START>
      </Datatake>
    </Product_Info>
    <Product_Image_Characteristics>
      <QUANTIFICATION_VALUES_LIST>
        <BOA_QUANTIFICATION_VALUE>10000</BOA_QUANTIFICATION_VALUE>
      </QUANTIFICATION_VALUES_LIST>
      <BOA_ADD_OFFSET_VALUES_LIST>
        <BOA_ADD_OFFSET band_id="3">-1000</BOA_ADD_OFFSET>
        <BOA_ADD_OFFSET band_id="7">-1000</BOA_ADD_OFFSET>
      </BOA_ADD_OFFSET_VALUES_LIST>
    </Product_Image_Characteristics>
  </n1:General_Info>
</n1:Level-2A_User_Product>
""",
                encoding="utf-8",
            )
            meta = vref._parse_s2_mtd_xml(s2_xml)
            self.assertEqual(meta["quant"], 10000.0)
            self.assertEqual(meta["offsets"]["3"], -1000.0)
            self.assertEqual(meta["datatake_id"], "DT_TEST_01")

            mtl_xml = Path(td) / "LC08_MTL.xml"
            mtl_xml.write_text(
                """<?xml version="1.0" encoding="UTF-8"?>
<LANDSAT_METADATA_FILE>
  <LEVEL2_SURFACE_REFLECTANCE_PARAMETERS>
    <REFLECTANCE_MULT_BAND_4>2.75E-05</REFLECTANCE_MULT_BAND_4>
    <REFLECTANCE_ADD_BAND_4>-0.2</REFLECTANCE_ADD_BAND_4>
    <REFLECTANCE_MULT_BAND_5>2.75E-05</REFLECTANCE_MULT_BAND_5>
    <REFLECTANCE_ADD_BAND_5>-0.2</REFLECTANCE_ADD_BAND_5>
  </LEVEL2_SURFACE_REFLECTANCE_PARAMETERS>
</LANDSAT_METADATA_FILE>
""",
                encoding="utf-8",
            )
            coeffs = vref._parse_landsat_mtl_xml(mtl_xml)
            self.assertEqual(coeffs[4], (2.75e-5, -0.2))
            self.assertEqual(coeffs[5], (2.75e-5, -0.2))

    def test_count_osm_turn_restrictions(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            osm_p = Path(td) / "roads.osm"
            osm_p.write_text(
                """<?xml version="1.0" encoding="UTF-8"?>
<osm version="0.6">
  <relation id="1">
    <member type="way" ref="10" role="from"/>
    <member type="node" ref="2" role="via"/>
    <member type="way" ref="20" role="to"/>
    <tag k="type" v="restriction"/>
    <tag k="restriction" v="no_left_turn"/>
  </relation>
  <relation id="2">
    <member type="way" ref="20" role="from"/>
    <member type="node" ref="3" role="via"/>
    <member type="way" ref="30" role="to"/>
    <tag k="type" v="restriction"/>
    <tag k="restriction" v="only_straight_on"/>
  </relation>
</osm>
""",
                encoding="utf-8",
            )
            self.assertEqual(vref.count_osm_turn_restrictions(osm_p), 2)

    def test_gtfs_dst_spring_forward_and_solve_s_synthetic_pure_stdlib(self) -> None:
        tz = ZoneInfo("Europe/Vienna")
        anchor = vref._gtfs_service_day_anchor_ts(dt.date(2044, 3, 27), tz)
        # 2044-03-27 is last Sunday of March -> CEST (UTC+2) at noon -> noon-12h = 2044-03-26 22:00:00Z
        expected = dt.datetime(2044, 3, 26, 22, 0, 0, tzinfo=dt.timezone.utc).timestamp()
        self.assertEqual(anchor, expected)

        with tempfile.TemporaryDirectory() as td:
            inp = Path(td) / "input"
            feed = inp / "data/feeds/op_alpha"
            feed.mkdir(parents=True)
            (inp / "prompt.md").write_text(
                "Count departures in UTC half-open interval `[2044-03-26T23:00:00Z, 2044-03-27T01:30:00Z)`.\n",
                encoding="utf-8",
            )
            (inp / "data/hub_crosswalk.csv").write_text(
                "hub_id,feed_id,stop_id\nHUB_01,op_alpha,S1\n",
                encoding="utf-8",
            )
            (feed / "agency.txt").write_text(
                "agency_id,agency_name,agency_url,agency_timezone\nA1,Alpha,https://a.example,Europe/Vienna\n",
                encoding="utf-8",
            )
            (feed / "calendar.txt").write_text(
                "service_id,monday,tuesday,wednesday,thursday,friday,saturday,sunday,start_date,end_date\n"
                "SAT,0,0,0,0,0,1,0,20440101,20441231\n"
                "SUN,0,0,0,0,0,0,1,20440101,20441231\n",
                encoding="utf-8",
            )
            (feed / "trips.txt").write_text(
                "route_id,service_id,trip_id\nR1,SAT,T_OVER\nR1,SUN,T_FREQ\n",
                encoding="utf-8",
            )
            (feed / "stop_times.txt").write_text(
                "trip_id,arrival_time,departure_time,stop_id,stop_sequence\n"
                "T_OVER,24:30:00,24:30:00,S1,1\n"
                "T_OVER,24:40:00,24:40:00,S2,2\n"
                "T_FREQ,00:00:00,00:00:00,S1,1\n"
                "T_FREQ,00:10:00,00:10:00,S2,2\n",
                encoding="utf-8",
            )
            # On 2044-03-27, anchor is 22:00Z; 02:00..03:00 step 1800s -> 00:00Z and 00:30Z (strict < end_time!)
            (feed / "frequencies.txt").write_text(
                "trip_id,start_time,end_time,headway_secs,exact_times\n"
                "T_FREQ,02:00:00,03:00:00,1800,1\n",
                encoding="utf-8",
            )
            ans = vref.solve_s_input(inp)
            # 1 overnight (23:30Z) + 2 frequency (00:00Z, 00:30Z) = 3
            self.assertEqual(ans, {"HUB_01": 3})

    def test_compare_against_truth_rel_per_field_and_nulls(self) -> None:
        truth = {
            "tolerance": {
                "type": "per_field",
                "fields": {
                    "catchment_km2": {"type": "rel", "value": 0.05, "min_abs": 0.03},
                    "mean_elev_m": {"type": "abs", "value": 0.6},
                },
            },
            "answer": {
                "G01": {"catchment_km2": 1.200, "mean_elev_m": 210.5},
            },
        }
        ok = vref.compare_against_truth(
            truth, {"G01": {"catchment_km2": 1.210, "mean_elev_m": 210.7}}
        )
        self.assertTrue(ok["pass"])
        bad = vref.compare_against_truth(
            truth, {"G01": {"catchment_km2": 1.400, "mean_elev_m": 210.5}}
        )
        self.assertFalse(bad["pass"])
        self.assertEqual(bad["values_over_tol"], 1)


@unittest.skipUnless(_HAS_GIS_STACK, "GIS/scientific stack not installed on plain host Python")
class TestSyntheticGisFixturesAllSolvers(unittest.TestCase):
    def test_solve_n4_synthetic_era5_land(self) -> None:
        import geopandas as gpd
        import netCDF4 as nc
        import numpy as np
        from shapely.geometry import box

        with tempfile.TemporaryDirectory() as td:
            inp = Path(td) / "input"
            data = inp / "data"
            data.mkdir(parents=True)
            (inp / "prompt.md").write_text(
                "Compute precipitation over `2020-05-02` through `2020-05-02`.\n",
                encoding="utf-8",
            )
            # Hours 1..50 since 2020-05-01 00:00 UTC -> covers May 1 (1..24) + May 2 (25..48) + May 3 (49..50)
            # Constant 1 mm/h (0.001 m/h) cumulative ERA5-Land reset at 01:00 UTC -> May 2 total = 24.0 mm
            hours = np.arange(1, 51, dtype=np.int64)
            tp = np.zeros((50, 2, 2), dtype=np.float32)
            running = 0.0
            for idx, h in enumerate(hours):
                hr = int(h % 24)
                running = 0.001 if hr == 1 else (running + 0.001)
                tp[idx] = running
            with nc.Dataset(data / "precip_tp.nc", "w") as ds:
                ds.title = "ERA5-Land hourly data from 1950 to present"
                ds.createDimension("valid_time", 50)
                ds.createDimension("lat", 2)
                ds.createDimension("lon", 2)
                tv = ds.createVariable("valid_time", "i8", ("valid_time",))
                tv.units = "hours since 2020-05-01 00:00:00"
                tv.calendar = "standard"
                tv[:] = hours
                ds.createVariable("lat", "f8", ("lat",))[:] = [48.1, 48.2]
                ds.createVariable("lon", "f8", ("lon",))[:] = [16.1, 16.2]
                tpv = ds.createVariable("tp", "f4", ("valid_time", "lat", "lon"))
                tpv.units = "m"
                tpv[:] = tp
            gpd.GeoDataFrame(
                [{"ZONE_ID": "Z01", "geometry": box(16.0, 48.0, 16.3, 48.3)}],
                crs="EPSG:4326",
            ).to_file(data / "zones.geojson", driver="GeoJSON")
            ans = vref.solve_n4_input(inp)
            self.assertEqual(ans, {"Z01": 24.0})

    def test_solve_p_synthetic_conservative_resampling(self) -> None:
        import geopandas as gpd
        import numpy as np
        import rasterio
        from rasterio.transform import from_origin
        from shapely.geometry import box

        with tempfile.TemporaryDirectory() as td:
            inp = Path(td) / "input"
            data = inp / "data"
            data.mkdir(parents=True)
            (inp / "prompt.md").write_text(
                "Map `data/pop_100m.tif` onto `data/target_grid_200m.tif` with `>= 300` residents.\n",
                encoding="utf-8",
            )
            # 4x4 grid at 100m in EPSG:32633 -> exact 2x2 grid at 200m
            src_tr = from_origin(500000.0, 5300400.0, 100.0, 100.0)
            pop = np.full((4, 4), 100.0, dtype=np.float32)
            pop[0:2, 2:4] = 50.0   # NE 200m cell = 200 (< 300)
            pop[2:4, 2:4] = -99999.0  # SE nodata -> 0
            with rasterio.open(
                data / "pop_100m.tif", "w", driver="GTiff", height=4, width=4, count=1,
                dtype="float32", crs="EPSG:32633", transform=src_tr, nodata=-99999.0,
            ) as ds:
                ds.write(pop, 1)
            dst_tr = from_origin(500000.0, 5300400.0, 200.0, 200.0)
            with rasterio.open(
                data / "target_grid_200m.tif", "w", driver="GTiff", height=2, width=2, count=1,
                dtype="uint8", crs="EPSG:32633", transform=dst_tr, nodata=0,
            ) as ds:
                ds.write(np.ones((2, 2), dtype=np.uint8), 1)
            gpd.GeoDataFrame(
                [{"ZONE_ID": "Z01", "geometry": box(500000.0, 5300000.0, 500400.0, 5300400.0)}],
                crs="EPSG:32633",
            ).to_crs("EPSG:4326").to_file(data / "zones.geojson", driver="GeoJSON")
            ans = vref.solve_p_input(inp)
            # NW=400 (>=300), SW=400 (>=300), NE=200 (<300), SE=0 -> total=1000, hi=800
            self.assertEqual(ans, {"Z01": {"total_pop": 1000, "high_density_pop": 800}})

    def test_solve_v_synthetic_multilayer_invalid_overlap(self) -> None:
        import geopandas as gpd
        from shapely.geometry import Polygon, box

        with tempfile.TemporaryDirectory() as td:
            inp = Path(td) / "input"
            data = inp / "data"
            data.mkdir(parents=True)
            (inp / "prompt.md").write_text("Compute green space.\n", encoding="utf-8")
            # 100m x 100m zone (= 1.0 ha) in UTM 33N
            x0, y0 = 600000.0, 5340000.0
            zone_poly = box(x0, y0, x0 + 100.0, y0 + 100.0)
            # Layer 1 (EPSG:4326): left half with a zero-area self-touching spike (invalid!)
            p_bad = Polygon(
                [(x0, y0), (x0 + 50.0, y0), (x0 + 60.0, y0), (x0 + 50.0, y0), (x0 + 50.0, y0 + 100.0), (x0, y0 + 100.0), (x0, y0)]
            )
            self.assertFalse(p_bad.is_valid)
            # Layer 2 (EPSG:3857): overlapping 50% right-shifted rectangle (25..75) -> union covers 0..75 = 75% = 0.75 ha
            p_ov = box(x0 + 25.0, y0, x0 + 75.0, y0 + 100.0)
            gpkg = data / "municipal_green.gpkg"
            gpd.GeoDataFrame([{"id": 1, "geometry": p_bad}], crs="EPSG:32633").to_crs("EPSG:4326").to_file(
                gpkg, layer="layer_a", driver="GPKG"
            )
            gpd.GeoDataFrame([{"id": 2, "geometry": p_ov}], crs="EPSG:32633").to_crs("EPSG:3857").to_file(
                gpkg, layer="layer_b", driver="GPKG"
            )
            gpd.GeoDataFrame([{"ZONE_ID": "Z01", "geometry": zone_poly}], crs="EPSG:32633").to_crs("EPSG:4326").to_file(
                data / "zones.geojson", driver="GeoJSON"
            )
            ans = vref.solve_v_input(inp)
            self.assertAlmostEqual(ans["Z01"]["green_ha"], 0.75, places=2)
            self.assertAlmostEqual(ans["Z01"]["green_pct"], 75.0, places=1)

    def test_solve_f_synthetic_datum_and_8conn_levee(self) -> None:
        import geopandas as gpd
        import numpy as np
        import pyproj
        import rasterio
        from rasterio.transform import from_bounds, from_origin
        from shapely.geometry import LineString, Point, box

        with tempfile.TemporaryDirectory() as td:
            inp = Path(td) / "input"
            data = inp / "data"
            data.mkdir(parents=True)
            (inp / "prompt.md").write_text("Estimate flood inundation.\n", encoding="utf-8")
            # 5x5 DEM at 100m (1 ha per cell) in EPSG:32633:
            # col 0-1: elev 10m (channel + floodplain), col 2: levee 20m, col 3-4: behind-levee polder 9m
            dem = np.full((5, 5), 10.0, dtype=np.float32)
            dem[:, 2] = 20.0
            dem[:, 3:5] = 9.0
            tr = from_origin(600000.0, 5340500.0, 100.0, 100.0)
            with rasterio.open(
                data / "dem_30m.tif", "w", driver="GTiff", height=5, width=5, count=1,
                dtype="float32", crs="EPSG:32633", transform=tr, nodata=-9999.0,
            ) as ds:
                ds.write(dem, 1)
            tf = pyproj.Transformer.from_crs("EPSG:32633", "EPSG:4326", always_xy=True)
            lon0, lat0 = tf.transform(599500.0, 5339500.0)
            lon1, lat1 = tf.transform(601000.0, 5341000.0)
            gtr = from_bounds(lon0, lat0, lon1, lat1, 4, 4)
            with rasterio.open(
                data / "datum_to_egm2008.tif", "w", driver="GTiff", height=4, width=4, count=1,
                dtype="float32", crs="EPSG:4326", transform=gtr, nodata=-9999.0,
            ) as ds:
                ds.write(np.full((4, 4), 1.5, dtype=np.float32), 1)
            # River runs down col 0 (x=600050, y=5340450..5340050)
            pts = [(600050.0, 5340450.0 - 100.0 * r, float(r) * 0.1) for r in range(5)]
            gpd.GeoDataFrame(
                [{"river_id": "R1"}], geometry=[LineString([(x, y) for x, y, _ in pts])], crs="EPSG:32633"
            ).to_crs("EPSG:4326").to_file(data / "river_centerline.geojson", driver="GeoJSON")
            gpd.GeoDataFrame(
                {"vertex_idx": list(range(5)), "river_km": [p[2] for p in pts]},
                geometry=[Point(p[0], p[1]) for p in pts], crs="EPSG:32633",
            ).to_crs("EPSG:4326").to_file(data / "river_vertices.geojson", driver="GeoJSON")
            # Gauge: zero_height_m=8.0, off=+1.5, W_cm=250 (2.5m) -> WSE = 12.0m (>10m, <20m levee!)
            glon, glat = tf.transform(600050.0, 5340250.0)
            (data / "gauges.csv").write_text(
                f"gauge_id,river_km,lon,lat,zero_height_m,zero_datum,W_cm\nG01,0.2,{glon:.6f},{glat:.6f},8.0,EPSG:5778,250\n",
                encoding="utf-8",
            )
            gpd.GeoDataFrame(
                [{"ZONE_ID": "Z01", "geometry": box(600000.0, 5340000.0, 600500.0, 5340500.0)}],
                crs="EPSG:32633",
            ).to_crs("EPSG:4326").to_file(data / "zones.geojson", driver="GeoJSON")
            # Building B1 in flooded col 1, B2 in behind-levee polder col 3 (protected!)
            gpd.GeoDataFrame(
                [
                    {"bldg_id": "B1", "ZONE_ID": "Z01", "geometry": box(600140.0, 5340240.0, 600160.0, 5340260.0)},
                    {"bldg_id": "B2", "ZONE_ID": "Z01", "geometry": box(600340.0, 5340240.0, 600360.0, 5340260.0)},
                ],
                crs="EPSG:32633",
            ).to_crs("EPSG:4326").to_file(data / "buildings.geojson", driver="GeoJSON")
            ans = vref.solve_f_input(inp)
            # Only cols 0..1 flood (10 cells * 1 ha = 10.0 ha), behind-levee polder stays dry -> 1 building exposed
            self.assertEqual(ans, {"Z01": {"flooded_ha": 10.0, "buildings_exposed": 1}})

    def test_solve_h_synthetic_depression_fill_and_snapping(self) -> None:
        import geopandas as gpd
        import numpy as np
        import rasterio
        from rasterio.transform import from_origin
        from shapely.geometry import Point

        with tempfile.TemporaryDirectory() as td:
            inp = Path(td) / "input"
            data = inp / "data"
            data.mkdir(parents=True)
            (inp / "prompt.md").write_text("Delineate catchment.\n", encoding="utf-8")
            # 5x5 DEM at 30m sloping strictly East (col 0 -> col 4) with a 5m pit at (2, 2)
            dem = np.zeros((5, 5), dtype=np.float32)
            for r in range(5):
                for c in range(5):
                    dem[r, c] = 100.0 - 2.0 * c + 0.5 * abs(r - 2)
            dem[2, 2] -= 5.0  # depression pit that Priority-Flood must fill!
            tr = from_origin(600000.0, 5340150.0, 30.0, 30.0)
            with rasterio.open(
                data / "dem_30m.tif", "w", driver="GTiff", height=5, width=5, count=1,
                dtype="float32", crs="EPSG:32633", transform=tr, nodata=-9999.0,
            ) as ds:
                ds.write(dem, 1)
            # Place GPS point 1 cell North of outlet (2, 4) -> (1, 4), snap_radius=45m snaps to (2, 4)
            gx, gy = rasterio.transform.xy(tr, 1, 4, offset="center")
            gpd.GeoDataFrame(
                [{"gauge_id": "G01", "snap_radius_m": 45.0, "geometry": Point(gx, gy)}],
                crs="EPSG:32633",
            ).to_crs("EPSG:4326").to_file(data / "pour_points.geojson", driver="GeoJSON")
            ans = vref.solve_h_input(inp)
            # Outlet (2, 4) drains all 25 cells (25 * 0.0009 km2 = 0.0225 -> 0.022 or 0.023 km2)
            self.assertGreaterEqual(ans["G01"]["catchment_km2"], 0.013)
            self.assertAlmostEqual(ans["G01"]["mean_elev_m"], float(np.mean(dem)), delta=2.0)

    def test_solve_n_synthetic_turn_restriction_counterfactual(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            inp = Path(td) / "input"
            data = inp / "data"
            data.mkdir(parents=True)
            (inp / "prompt.md").write_text(
                "Shortest driving distance within `5000` m.\n", encoding="utf-8"
            )
            # Diamond network: D(1) --w1--> V(2) --w2--> T(3) [short direct], forbidden by no_straight_on!
            # Legal detour: D(1) --w3--> A(4) --w4--> T(3) [longer]
            (data / "roads.osm").write_text(
                """<?xml version="1.0" encoding="UTF-8"?>
<osm version="0.6">
  <node id="1" lat="48.2000" lon="16.3700"/>
  <node id="2" lat="48.2000" lon="16.3710"/>
  <node id="3" lat="48.2000" lon="16.3720"/>
  <node id="4" lat="48.2020" lon="16.3710"/>
  <way id="10"><nd ref="1"/><nd ref="2"/><tag k="highway" v="residential"/></way>
  <way id="20"><nd ref="2"/><nd ref="3"/><tag k="highway" v="residential"/></way>
  <way id="30"><nd ref="1"/><nd ref="4"/><tag k="highway" v="residential"/></way>
  <way id="40"><nd ref="4"/><nd ref="3"/><tag k="highway" v="residential"/></way>
  <relation id="99">
    <member type="way" ref="10" role="from"/>
    <member type="node" ref="2" role="via"/>
    <member type="way" ref="20" role="to"/>
    <tag k="type" v="restriction"/>
    <tag k="restriction" v="no_straight_on"/>
  </relation>
</osm>
""",
                encoding="utf-8",
            )
            (data / "depots.geojson").write_text(
                json.dumps(
                    {
                        "type": "FeatureCollection",
                        "features": [
                            {"type": "Feature", "properties": {"depot_id": "D01"}, "geometry": {"type": "Point", "coordinates": [16.3700, 48.2000]}}
                        ],
                    }
                ),
                encoding="utf-8",
            )
            (data / "targets.geojson").write_text(
                json.dumps(
                    {
                        "type": "FeatureCollection",
                        "features": [
                            {"type": "Feature", "properties": {"target_id": "T01"}, "geometry": {"type": "Point", "coordinates": [16.3720, 48.2000]}}
                        ],
                    }
                ),
                encoding="utf-8",
            )
            with_tr = vref.solve_n_input(inp, enforce_turn_restrictions=True)
            without_tr = vref.solve_n_input(inp, enforce_turn_restrictions=False)
            self.assertIsNotNone(with_tr["T01"])
            self.assertIsNotNone(without_tr["T01"])
            # Enforcing turn restriction forces the longer detour through node 4 (> 300 m extra)
            self.assertGreater(float(with_tr["T01"]) - float(without_tr["T01"]), 250.0)

    def test_solve_r_synthetic_s2_timeseries(self) -> None:
        import geopandas as gpd
        import numpy as np
        import rasterio
        from rasterio.transform import from_origin
        from shapely.geometry import box

        with tempfile.TemporaryDirectory() as td:
            inp = Path(td) / "input"
            pdir = inp / "data/products/S2A_20210712_N0500"
            pdir.mkdir(parents=True)
            (inp / "prompt.md").write_text(
                "For summer 2021 acquisitions sensed `2021-06-01` through `2021-08-31` UTC.\n",
                encoding="utf-8",
            )
            tr = from_origin(600000.0, 5340040.0, 10.0, 10.0)
            with rasterio.open(
                inp / "data/target_grid_10m.tif", "w", driver="GTiff", height=4, width=4, count=1,
                dtype="uint8", crs="EPSG:32633", transform=tr, nodata=0,
            ) as ds:
                ds.write(np.ones((4, 4), dtype=np.uint8), 1)
            # PB 05.00 offset = -1000: B04 DN=2000 -> refl=0.1, B08 DN=4000 -> refl=0.3 -> NDVI = 0.2/0.4 = 0.5
            prof_u16 = dict(driver="GTiff", height=4, width=4, count=1, dtype="uint16", crs="EPSG:32633", transform=tr, nodata=0)
            with rasterio.open(pdir / "B04.tif", "w", **prof_u16) as ds:
                ds.write(np.full((4, 4), 2000, dtype=np.uint16), 1)
            with rasterio.open(pdir / "B08.tif", "w", **prof_u16) as ds:
                ds.write(np.full((4, 4), 4000, dtype=np.uint16), 1)
            with rasterio.open(
                pdir / "SCL.tif", "w", driver="GTiff", height=4, width=4, count=1,
                dtype="uint8", crs="EPSG:32633", transform=tr, nodata=0,
            ) as ds:
                ds.write(np.full((4, 4), 4, dtype=np.uint8), 1)
            (pdir / "MTD_MSIL2A.xml").write_text(
                """<?xml version="1.0" encoding="UTF-8"?>
<n1:Level-2A_User_Product xmlns:n1="https://psd-14.sentinel2.eo.esa.int/PSD/User_Product_Level-2A.xsd">
  <n1:General_Info>
    <Product_Info>
      <PRODUCT_START_TIME>2021-07-12T10:10:21Z</PRODUCT_START_TIME>
      <GENERATION_TIME>2024-03-14T08:00:00Z</GENERATION_TIME>
      <Datatake datatakeIdentifier="DT_SYN_01">
        <DATATAKE_SENSING_START>2021-07-12T10:10:21Z</DATATAKE_SENSING_START>
      </Datatake>
    </Product_Info>
    <Product_Image_Characteristics>
      <QUANTIFICATION_VALUES_LIST>
        <BOA_QUANTIFICATION_VALUE>10000</BOA_QUANTIFICATION_VALUE>
      </QUANTIFICATION_VALUES_LIST>
      <BOA_ADD_OFFSET_VALUES_LIST>
        <BOA_ADD_OFFSET band_id="3">-1000</BOA_ADD_OFFSET>
        <BOA_ADD_OFFSET band_id="7">-1000</BOA_ADD_OFFSET>
      </BOA_ADD_OFFSET_VALUES_LIST>
    </Product_Image_Characteristics>
  </n1:General_Info>
</n1:Level-2A_User_Product>
""",
                encoding="utf-8",
            )
            gpd.GeoDataFrame(
                [{"ZONE_ID": "Z01", "geometry": box(600000.0, 5340000.0, 600040.0, 5340040.0)}],
                crs="EPSG:32633",
            ).to_crs("EPSG:4326").to_file(inp / "data/zones.geojson", driver="GeoJSON")
            ans = vref.solve_r_input(inp)
            self.assertEqual(ans, {"Z01": {"n_clear_acq": 1, "ndvi_p50": 0.5}})


class TestCommittedP2bP3VerificationReport(unittest.TestCase):
    def test_verify_existing_committed_report(self) -> None:
        report_path = REPO_ROOT / "results/independent_reference_verification_p2b_p3.json"
        rep = vref.verify_existing_report(report_path)

        # Canonical digest check
        body = {k: v for k, v in rep.items() if k != "report_sha256"}
        canon = json.dumps(body, sort_keys=True, ensure_ascii=False).encode("utf-8")
        self.assertEqual(hashlib.sha256(canon).hexdigest(), rep["report_sha256"])

        # Zero-tool-import proof
        guard = rep["zero_shared_code_guard"]
        self.assertTrue(guard["zero_tool_imports_verified"])
        self.assertTrue(guard["ast_pre_run"]["ast_audit_passed"])
        self.assertTrue(guard["ast_post_run"]["ast_audit_passed"])
        self.assertTrue(guard["runtime_sys_modules_post_run"]["runtime_sys_modules_clean"])

        # Exact counts across all 4 suites and 8 families (348 verified; honest primary pass + F diagnostic)
        s = rep["summary"]
        self.assertEqual(s["total_tasks"], 348)
        self.assertEqual(s["n_verified"], 348)
        self.assertEqual(s["total_passed"], 338)
        self.assertEqual(s["total_failed"], 10)
        self.assertEqual(s["by_suite"]["rq2_p2b_pilot"]["n_verified"], 60)
        self.assertEqual(s["by_suite"]["rq2_p2b_pilot"]["n_passed"], 58)
        self.assertEqual(s["by_suite"]["rq2_p2b_confirmatory"]["n_verified"], 150)
        self.assertEqual(s["by_suite"]["rq2_p2b_confirmatory"]["n_passed"], 142)
        self.assertEqual(s["by_suite"]["rq2_p3_eval"]["n_verified"], 120)
        self.assertEqual(s["by_suite"]["rq2_p3_eval"]["n_passed"], 120)
        self.assertEqual(s["by_suite"]["rq2_p3_eval"]["max_abs_diff"], 0.0)
        self.assertEqual(s["by_suite"]["rq2_p3_author_dev"]["n_verified"], 18)
        self.assertEqual(s["by_suite"]["rq2_p3_author_dev"]["n_passed"], 18)
        self.assertEqual(s["by_suite"]["rq2_p3_author_dev"]["max_abs_diff"], 0.0)

        # All 7 families other than F match truth with exact 0.0 max_abs_diff (286/286)
        for fam in ("N4", "P", "V", "H", "R", "N", "S"):
            exp_n = vref.EXPECTED_FAMILY_COUNTS[fam]
            self.assertEqual(s["by_family"][fam]["n_passed"], exp_n)
            self.assertEqual(s["by_family"][fam]["n_failed"], 0)
            self.assertEqual(s["by_family"][fam]["max_abs_diff"], 0.0)

        # Family F honest primary result (52/62) + WGS84 roundtrip boundary diagnostic (62/62 at 1mm snap)
        self.assertEqual(s["by_family"]["F"]["n_verified"], 62)
        self.assertEqual(s["by_family"]["F"]["n_passed"], 52)
        self.assertEqual(s["by_family"]["F"]["n_failed"], 10)
        fd = rep["p2b_f_zone_boundary_roundtrip_diagnostic"]
        self.assertEqual(fd["n_f_tasks"], 62)
        self.assertEqual(fd["n_raw_passed"], 52)
        self.assertEqual(fd["n_raw_failed"], 10)
        self.assertEqual(fd["n_snapped_1mm_passed"], 62)
        self.assertEqual(fd["n_snapped_1mm_failed"], 0)
        self.assertEqual(fd["n_buildings_exposed_exact_match"], 62)
        self.assertEqual(len(fd["raw_failed_cases"]), 10)
        for row in fd["raw_failed_cases"]:
            self.assertTrue(row["boundary_on_cell_center_row"])
            self.assertTrue(row["snapped_1mm_pass"])
            self.assertTrue(row["buildings_exposed_exact_match"])
            self.assertNotIn("answer", row)
            self.assertNotIn("truth", row)

        # M1 P3 N-h2 turn-restriction counterfactual check
        cf = rep["p3_n_h2_turn_restriction_counterfactual"]
        self.assertTrue(cf["all_n_h2_prompts_include_access_convention_block"])
        self.assertFalse(cf["any_n_h2_prompt_mentions_turn_restriction"])
        self.assertEqual(cf["eval_n_h2"]["n_tasks"], 24)
        self.assertEqual(cf["eval_n_h2"]["with_turn_restrictions"]["n_passed"], 24)
        self.assertEqual(cf["eval_n_h2"]["without_turn_restrictions"]["n_passed"], 0)
        self.assertEqual(cf["author_dev_n_h2"]["n_tasks"], 4)
        self.assertEqual(cf["author_dev_n_h2"]["with_turn_restrictions"]["n_passed"], 4)
        self.assertEqual(cf["author_dev_n_h2"]["without_turn_restrictions"]["n_passed"], 0)
        self.assertEqual(cf["combined_n_h2"]["with_turn_restrictions"]["n_passed"], 28)
        self.assertEqual(cf["combined_n_h2"]["without_turn_restrictions"]["n_passed"], 0)
        self.assertEqual(cf["eval_n_h1_control"]["without_turn_restrictions"]["n_passed"], 16)
        self.assertEqual(cf["author_dev_n_h1_control"]["without_turn_restrictions"]["n_passed"], 2)

        # Hygiene: zero host paths & zero raw ground-truth answer values anywhere
        raw_text = report_path.read_text(encoding="utf-8")
        self.assertNotIn("/home/", raw_text)
        self.assertNotIn("/tmp/", raw_text)
        self.assertNotIn("/nix/store/", raw_text)
        for row in rep["per_case"]:
            self.assertNotIn("answer", row)
            self.assertNotIn("truth", row)
            if row["family"] != "F":
                self.assertTrue(row["pass"])
        for row in cf["per_case_n_h2"]:
            self.assertNotIn("answer", row)
            self.assertNotIn("truth", row)

    def test_cli_verify_existing_exits_zero(self) -> None:
        rc = vref.main(["--verify-existing"])
        self.assertEqual(rc, 0)


if __name__ == "__main__":
    unittest.main()

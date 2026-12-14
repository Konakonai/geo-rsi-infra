"""Comprehensive unit & O1/O2/O3 non-oracle verification tests for `tools_rq2/`."""

from __future__ import annotations

import csv
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import rasterio
from rasterio.transform import from_origin

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from tools_rq2.capsules import (
    CAPSULES,
    DOMAIN_REF_SIGNATURES,
    NEUTRAL_TOOL_POINTERS,
    TOOL_IO_SIGNATURES,
    capsule_sha256,
    format_tool_pointer,
)
from tools_rq2.opaque_pack import pack_tool_file


def _run_py(script: Path, *args: str, check: bool = True) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, str(script), *args],
        capture_output=True,
        text=True,
        check=check,
    )


def test_capsules_and_pointers():
    expected_shas = {
        "R": "ab12669216fce478bca77c61c39e0ef336e4c97534d53e7c505ba8fe94006335",
        "N": "b4d306c8137235aaa76f593054c5c9475524f35816cc54a6aa2245d27ed83496",
        "S": "b0fdc9d94138b32869dc2a0c6b5fc256ae263fc8b10b051c3088053b0bbac1cb",
        "N4": "d1c6278784f69a7635150bf90c74665f602433e5ba74306a47679377aab6ef83",
    }
    for fam, exp_sha in expected_shas.items():
        txt = CAPSULES[fam]
        wc = len(txt.split())
        assert 80 <= wc <= 220, f"Capsule {fam} unexpected word count: {wc}"
        assert capsule_sha256(fam) == exp_sha, f"Capsule {fam} SHA drifted from rq2-spec-v0!"
    assert "busway" in CAPSULES["N"] and "customers" in CAPSULES["N"]
    assert "noon minus 12 hours" in CAPSULES["S"] and "exact_times = 1" in CAPSULES["S"]

    # R pointer must name Sentinel-2 / Landsat scene directories & surface-reflectance / QA with ZERO K_R spoilers
    r_sig = NEUTRAL_TOOL_POINTERS["R"]
    assert r_sig == TOOL_IO_SIGNATURES["radiometry.py"]
    assert "calibrates Sentinel-2 / Landsat scene directories (including nested folders) to surface-reflectance float32 GeoTIFFs" in r_sig
    assert "parses scene metadata" not in r_sig.lower()
    ptr = format_tool_pointer(["inspect_geo.py", "radiometry.py"])
    assert "Workspace Tools (check available /work/tools/*.py with --help before writing custom data loaders):" in ptr
    for spoiler in (
        "BOA_ADD_OFFSET", "QUANTIFICATION", "REFLECTANCE_MULT", "REFLECTANCE_ADD",
        "-1000", "10000", "2.75e-5", "04.00", "05.00", "Collection-1",
        "MTD_MSIL2A", "MTL", "QA_PIXEL", "bit 0", "dilated", "cirrus",
    ):
        assert spoiler.lower() not in ptr.lower(), f"K_R spoiler {spoiler!r} leaked into tool pointer!"

    # a6 domain_ref.py pointer: generic fallback + per-family format-noun parity with zero domain-rule spoilers
    a6_ptr_generic = format_tool_pointer(["inspect_geo.py", "domain_ref.py"])
    assert "/work/tools/domain_ref.py" in a6_ptr_generic
    for fam, exp_sig in DOMAIN_REF_SIGNATURES.items():
        a6_fam_ptr = format_tool_pointer(["inspect_geo.py", "domain_ref.py"], family=fam)
        assert exp_sig in a6_fam_ptr
        for spoiler in ("BOA_ADD_OFFSET", "-1000", "oneway", "busway", "calendar_dates", "noon minus 12", "exact_times", "tp(t)"):
            assert spoiler.lower() not in a6_fam_ptr.lower(), f"Rule spoiler {spoiler!r} leaked into a6 {fam} pointer!"
    print("Capsules & neutral pointers OK:", {f: capsule_sha256(f)[:10] for f in ("R", "N", "S", "N4")})


def test_radiometry_tool():
    tool = REPO_ROOT / "tools_rq2" / "radiometry.py"
    assert _run_py(tool, "--help").returncode == 0
    cal_help = _run_py(tool, "calibrate", "--help").stdout
    assert "supports nested scene folders" in cal_help
    assert "SELFTEST OK" in _run_py(tool, "--selftest", ".").stdout

    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        # 1. Mixed product tree: S2 PB05 (-1000) + S2 PB03 (no offset) + Landsat C2 L2 + QA_PIXEL
        s2_new = root / "in" / "s2_c1"
        s2_old = root / "in" / "s2_pb03"
        ls_dir = root / "in" / "ls8"
        for d in (s2_new, s2_old, ls_dir):
            d.mkdir(parents=True)

        tr = from_origin(0, 1, 0.1, 0.1)
        prof = dict(driver="GTiff", height=4, width=4, count=1, dtype="uint16", crs="EPSG:4326", transform=tr, nodata=0)

        (s2_new / "MTD_MSIL2A.xml").write_text(
            "<MTD><PROCESSING_BASELINE>05.00</PROCESSING_BASELINE>"
            "<BOA_QUANTIFICATION_VALUE>10000</BOA_QUANTIFICATION_VALUE>"
            "<BOA_ADD_OFFSET band_id=\"3\">-1000</BOA_ADD_OFFSET>"
            "<BOA_ADD_OFFSET band_id=\"7\">-1000</BOA_ADD_OFFSET></MTD>",
            encoding="utf-8",
        )
        with rasterio.open(s2_new / "B04.tif", "w", **prof) as ds:
            arr = np.full((4, 4), 2500, dtype=np.uint16)
            arr[0, 0] = 0  # fill -> NaN
            ds.write(arr, 1)

        (s2_old / "MTD_MSIL2A.xml").write_text(
            "<MTD><PROCESSING_BASELINE>03.01</PROCESSING_BASELINE>"
            "<BOA_QUANTIFICATION_VALUE>10000</BOA_QUANTIFICATION_VALUE></MTD>",
            encoding="utf-8",
        )
        with rasterio.open(s2_old / "B04.tif", "w", **prof) as ds:
            ds.write(np.full((4, 4), 2500, dtype=np.uint16), 1)

        (ls_dir / "LC08_MTL.xml").write_text(
            "<LANDSAT_METADATA_FILE><PRODUCT_CONTENTS><LANDSAT_PRODUCT_ID>LC08_TEST</LANDSAT_PRODUCT_ID></PRODUCT_CONTENTS>"
            "<LEVEL2_SURFACE_REFLECTANCE_PARAMETERS>"
            "<REFLECTANCE_MULT_BAND_4>2.7500E-05</REFLECTANCE_MULT_BAND_4>"
            "<REFLECTANCE_ADD_BAND_4>-0.200000</REFLECTANCE_ADD_BAND_4>"
            "</LEVEL2_SURFACE_REFLECTANCE_PARAMETERS></LANDSAT_METADATA_FILE>",
            encoding="utf-8",
        )
        with rasterio.open(ls_dir / "LC08_SR_B4.TIF", "w", **prof) as ds:
            ds.write(np.full((4, 4), 10000, dtype=np.uint16), 1)
        with rasterio.open(ls_dir / "LC08_QA_PIXEL.TIF", "w", **prof) as ds:
            qa = np.full((4, 4), 21824, dtype=np.uint16)  # bit 6 clear
            qa[0, 0] = 23888  # bit 4 cloud shadow + bit 6 clear
            qa[0, 1] = 22280  # bit 3 cloud
            ds.write(qa, 1)

        out = root / "out"
        p = _run_py(tool, "calibrate", str(root / "in"), str(out))
        assert "calibrated 3 spectral raster" in p.stdout

        with rasterio.open(out / "s2_c1" / "B04.tif") as ds:
            a = ds.read(1)
            assert np.isnan(a[0, 0]) and abs(float(a[1, 1]) - 0.15) < 1e-5
        with rasterio.open(out / "s2_pb03" / "B04.tif") as ds:
            assert abs(float(ds.read(1)[1, 1]) - 0.25) < 1e-5
        with rasterio.open(out / "ls8" / "LC08_SR_B4.TIF") as ds:
            assert abs(float(ds.read(1)[1, 1]) - (10000 * 2.75e-5 - 0.2)) < 1e-5

        # QA bit unpacker check
        qa_out = root / "qa_bits"
        _run_py(tool, "qa-bits", str(out / "ls8" / "LC08_QA_PIXEL.TIF"), str(qa_out), "--product", "landsat-c2")
        with rasterio.open(qa_out / "qa_cloud_shadow.tif") as ds:
            assert int(ds.read(1)[0, 0]) == 1 and int(ds.read(1)[1, 1]) == 0
        with rasterio.open(qa_out / "qa_clear.tif") as ds:
            assert int(ds.read(1)[0, 0]) == 1 and int(ds.read(1)[0, 1]) == 0

        # O3 / fail-closed negative control: uncalibrated integer GeoTIFF without XML/tags MUST exit 2!
        bad_dir = root / "bad_in"
        bad_dir.mkdir()
        with rasterio.open(bad_dir / "mystery_band.tif", "w", **prof) as ds:
            ds.write(np.full((4, 4), 1000, dtype=np.uint16), 1)
        p_bad = _run_py(tool, "calibrate", str(bad_dir), str(root / "bad_out"), check=False)
        assert p_bad.returncode == 2, f"Expected fail-closed rc=2, got {p_bad.returncode}"
    print("radiometry.py tests PASSED (S2 PB05/PB03, Landsat C2, QA bits, fail-closed)!")


def test_osm_graph_tool():
    tool = REPO_ROOT / "tools_rq2" / "osm_graph.py"
    assert _run_py(tool, "--help").returncode == 0
    assert "SELFTEST OK" in _run_py(tool, "--selftest", ".").stdout

    osm_xml = """<?xml version="1.0" encoding="UTF-8"?>
<osm version="0.6">
  <node id="1" lat="48.2000" lon="16.3700"/>
  <node id="2" lat="48.2000" lon="16.3710"/>
  <node id="3" lat="48.2010" lon="16.3710"/>
  <node id="4" lat="48.2000" lon="16.3720"/>
  <node id="5" lat="48.1990" lon="16.3710"/>
  <way id="10"><nd ref="1"/><nd ref="2"/><tag k="highway" v="primary"/><tag k="oneway" v="yes"/></way>
  <way id="11"><nd ref="2"/><nd ref="3"/><tag k="highway" v="residential"/></way>
  <way id="12"><nd ref="2"/><nd ref="4"/><tag k="highway" v="residential"/><tag k="oneway" v="-1"/></way>
  <way id="13"><nd ref="2"/><nd ref="5"/><tag k="highway" v="secondary"/><tag k="junction" v="roundabout"/></way>
  <way id="14"><nd ref="1"/><nd ref="3"/><tag k="highway" v="busway"/></way>
  <way id="15"><nd ref="1"/><nd ref="4"/><tag k="highway" v="service"/><tag k="access" v="customers"/></way>
  <relation id="100">
    <member type="way" ref="10" role="from"/>
    <member type="node" ref="2" role="via"/>
    <member type="way" ref="13" role="to"/>
    <tag k="type" v="restriction"/><tag k="restriction" v="only_right_turn"/>
  </relation>
</osm>
"""
    with tempfile.TemporaryDirectory() as td:
        p_osm = Path(td) / "net.osm"
        p_osm.write_text(osm_xml, encoding="utf-8")
        out = Path(td) / "graph"
        _run_py(tool, "build", str(p_osm), str(out), "--profile", "drive")
        edges = list(csv.DictReader((out / "edges.csv").open()))
        wids = {e["way_id"] for e in edges}
        # busway (14) and customers (15) MUST be excluded!
        assert "14" not in wids and "15" not in wids
        # way 10 oneway=yes -> only 1->2
        assert [(e["u"], e["v"]) for e in edges if e["way_id"] == "10"] == [("1", "2")]
        # way 12 oneway=-1 -> only 4->2
        assert [(e["u"], e["v"]) for e in edges if e["way_id"] == "12"] == [("4", "2")]
        # way 13 roundabout -> implied forward 2->5 only
        assert [(e["u"], e["v"]) for e in edges if e["way_id"] == "13"] == [("2", "5")]
        # only_right_turn from way 10 at node 2 allows ONLY way 13 (blocks turning onto way 11!)
        e_by_id = {e["edge_id"]: e for e in edges}
        turns = list(csv.DictReader((out / "turn_graph.csv").open()))
        from_10_to_ways = {e_by_id[t["to_edge"]]["way_id"] for t in turns if e_by_id[t["from_edge"]]["way_id"] == "10"}
        assert from_10_to_ways == {"13"}, f"only_* failed: got {from_10_to_ways}"
    print("osm_graph.py tests PASSED (busway/customers excluded, oneway=-1, roundabout, only_* turn graph)!")


def test_gtfs_service_tool():
    tool = REPO_ROOT / "tools_rq2" / "gtfs_service.py"
    assert _run_py(tool, "--help").returncode == 0
    assert "SELFTEST OK" in _run_py(tool, "--selftest", ".").stdout

    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        # Two feeds with COLLIDING service_id="S1" and trip_id="T1" on DST fall-back day 2026-10-25
        f1 = root / "op_one"
        f2 = root / "op_two"
        f1.mkdir(); f2.mkdir()
        for f in (f1, f2):
            (f / "agency.txt").write_text("agency_id,agency_name,agency_url,agency_timezone\n1,Op,https://x,Europe/Vienna\n", encoding="utf-8")
            (f / "routes.txt").write_text("route_id,route_short_name\nR1,10\n", encoding="utf-8")
            (f / "trips.txt").write_text("route_id,service_id,trip_id\nR1,S1,T1\n", encoding="utf-8")

        # Feed 1: calendar.txt runs Sat+Sun; S1 removed on Sun 20261025 via exception_type=2, runs on Sat 20261024 at 25:30:00!
        (f1 / "calendar.txt").write_text(
            "service_id,monday,tuesday,wednesday,thursday,friday,saturday,sunday,start_date,end_date\n"
            "S1,0,0,0,0,0,1,1,20260101,20261231\n",
            encoding="utf-8",
        )
        (f1 / "calendar_dates.txt").write_text("service_id,date,exception_type\nS1,20261025,2\n", encoding="utf-8")
        (f1 / "stop_times.txt").write_text(
            "trip_id,arrival_time,departure_time,stop_id,stop_sequence\nT1,25:30:00,25:30:00,ST1,1\nT1,25:45:00,25:45:00,ST2,2\n",
            encoding="utf-8",
        )

        # Feed 2: calendar_dates-ONLY feed (no calendar.txt!) where SAME service_id="S1" IS active on Sun 20261025 with frequencies exact_times=1
        (f2 / "calendar_dates.txt").write_text("service_id,date,exception_type\nS1,20261025,1\n", encoding="utf-8")
        (f2 / "stop_times.txt").write_text(
            "trip_id,arrival_time,departure_time,stop_id,stop_sequence\nT1,00:00:00,00:00:00,ST1,1\nT1,00:15:00,00:15:00,ST2,2\n",
            encoding="utf-8",
        )
        # 01:00..02:00 every 1800s -> strictly < end_time => 01:00 and 01:30 (2 departures, NOT 3!)
        (f2 / "frequencies.txt").write_text(
            "trip_id,start_time,end_time,headway_secs,exact_times\nT1,01:00:00,02:00:00,1800,1\n",
            encoding="utf-8",
        )

        out = root / "deps.csv"
        st_out = root / "stops.csv"
        _run_py(tool, "departures", str(f1), str(f2), "--date", "20261025", "--prev-day", "--out", str(out), "--stop-events", str(st_out))
        rows = list(csv.DictReader(out.open()))
        # Expect 1 prev-day trip from op_one (20261024 noon-12h = 2026-10-23T22:00Z + 25.5h = 2026-10-24T23:30Z)
        # + 2 frequency trips from op_two (20261025 noon-12h = 2026-10-24T23:00Z + 1.0h/1.5h = 2026-10-25T00:00Z & 00:30Z)
        assert len(rows) == 3, f"Expected 3 rows, got {rows}"
        f1_rows = [r for r in rows if r["feed_id"] == "op_one"]
        f2_rows = [r for r in rows if r["feed_id"] == "op_two"]
        assert len(f1_rows) == 1 and f1_rows[0]["from_prev_service_day"] == "1" and f1_rows[0]["origin_iso_utc"] == "2026-10-24T23:30:00Z"
        assert [r["origin_iso_utc"] for r in f2_rows] == ["2026-10-25T00:00:00Z", "2026-10-25T00:30:00Z"]

        # Multi-date comma-separated --date deduplication across overlapping --prev-day windows
        dep_help = " ".join(_run_py(tool, "departures", "--help").stdout.split())
        assert "comma-separated to expand multiple dates without duplicate --prev-day rows" in dep_help
        assert "UTC+" not in dep_help

        out_multi = root / "deps_multi.csv"
        st_multi = root / "stops_multi.csv"
        _run_py(tool, "departures", str(f1), str(f2), "--date", "20261024,20261025", "--prev-day", "--out", str(out_multi), "--stop-events", str(st_multi))
        m_rows = list(csv.DictReader(out_multi.open()))
        m_stops = list(csv.DictReader(st_multi.open()))
        # op_one on 20261024 (1 trip at 25:30) MUST appear ONCE (not duplicated by 20261025 --prev-day!),
        # plus op_two's 2 frequency trips on 20261025 => 3 unique departures, 6 unique stop events!
        dep_keys = [(r["feed_id"], r["service_date"], r["trip_id"], r["instance_idx"]) for r in m_rows]
        assert len(dep_keys) == len(set(dep_keys)) == 3, f"Duplicate or wrong multi-date departures: {m_rows}"
        stop_keys = [(r["feed_id"], r["service_date"], r["trip_id"], r["instance_idx"], r["stop_id"], r["gtfs_time"]) for r in m_stops]
        assert len(stop_keys) == len(set(stop_keys)) == 6, f"Duplicate or wrong multi-date stop events: {m_stops}"

        # Repeated identical date in --date also deduplicates cleanly
        out_dup = root / "deps_dup.csv"
        _run_py(tool, "departures", str(f1), str(f2), "--date", "20261025,20261025", "--prev-day", "--out", str(out_dup))
        assert len(list(csv.DictReader(out_dup.open()))) == 3
    print("gtfs_service.py tests PASSED (multi-feed isolation, calendar_dates-only, prev-day >=24h, DST noon-12h, exact_times=1, multi-date dedup)!")


def test_decoy_and_opaque_anchors():
    decoy = REPO_ROOT / "tools_rq2" / "decoy_stats.py"
    assert _run_py(decoy, "--help").returncode == 0
    assert "SELFTEST OK" in _run_py(decoy, "--selftest", str(REPO_ROOT / "tools_rq2")).stdout

    # Verify opaque_pack runs radiometry.py --selftest identically without exposing readable source formulas
    opaque_src = pack_tool_file(REPO_ROOT / "tools_rq2" / "radiometry.py")
    assert "BOA_ADD_OFFSET" not in opaque_src and "REFLECTANCE_MULT" not in opaque_src
    with tempfile.TemporaryDirectory() as td:
        op = Path(td) / "radiometry.py"
        op.write_text(opaque_src, encoding="utf-8")
        assert _run_py(op, "--help").returncode == 0
        assert "SELFTEST OK" in _run_py(op, "--selftest", ".").stdout
    print("decoy_stats.py & opaque_pack.py tests PASSED!")


if __name__ == "__main__":
    test_capsules_and_pointers()
    test_radiometry_tool()
    test_osm_graph_tool()
    test_gtfs_service_tool()
    test_decoy_and_opaque_anchors()
    print("ALL RQ2 TOOL TESTS PASSED!")

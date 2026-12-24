#!/usr/bin/env python3
"""Unit tests of the tool-depth study (stdlib unittest; GIS python; no model calls, no formal seeds)."""

from __future__ import annotations

import contextlib
import copy
import hashlib
import io
import json
import shutil
import subprocess
import sys
import tempfile
import threading
import unittest
import warnings
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace
from unittest import mock
from zoneinfo import ZoneInfo

import httpx

REPO_ROOT = Path(__file__).resolve().parent.parent
for _p in (REPO_ROOT, REPO_ROOT / "scripts"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import analyze_rq2_v3_depth as an  # noqa: E402
import run_rq2_v3_depth as rn  # noqa: E402
import verify_v3_depth_offline as ver  # noqa: E402
from benchmarks import gen_v3_depth as gen  # noqa: E402
from benchmarks import gen_v3_depth_transit as transit  # noqa: E402
from benchmarks import registry  # noqa: E402
from benchmarks import v3_depth_gate as gate  # noqa: E402


def write_pool(pool: Path, mode: str, instances: list[dict], **more) -> None:
    """`manifest.json` as the generator writes it, with the digests of the files that are there now."""
    rows = [{**m, "files": gate.item_files(pool / m["case"])} for m in instances]
    (pool / "manifest.json").write_text(json.dumps({"mode": f"v3_depth_{mode}", "instances": rows, **more}))


@contextlib.contextmanager
def changed_item(case: Path, change: str):
    """One of four ways in which an item can stop being the one that was checked; undone at the end."""
    path = case / {"prompt": "input/prompt.md", "truth": "hidden/truth.json", "added": "input/data/new.txt", "removed": "input/prompt.md"}[change]
    before = path.read_bytes() if path.exists() else None
    if change == "removed":
        path.unlink()
    else:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes((before or b"") + b" ")
    try:
        yield
    finally:
        path.unlink(missing_ok=True) if before is None else path.write_bytes(before)


class TestToolsAndPrompts(unittest.TestCase):
    def test_shallow_selftests(self) -> None:
        for name in ("osm_graph.py", "gtfs_service.py"):
            with tempfile.TemporaryDirectory() as td:
                p = subprocess.run([sys.executable, "-B", str(REPO_ROOT / "tools_rq2/shallow" / name), "--selftest", td],
                                   capture_output=True, text=True, check=False)
            self.assertEqual(p.returncode, 0, p.stderr)
            self.assertIn("SELFTEST OK", p.stdout)

    def test_static_checks_of_the_verifier(self) -> None:
        self.assertTrue(ver.check_a()[0])
        self.assertTrue(ver.check_b()[0])
        ok, note = ver.check_c({"N": [], "S": []})
        self.assertTrue(ok, note)
        self.assertFalse(ver.check_c({"N": ["blocked_turns=1"], "S": []})[0])
        self.assertEqual(ver.static_io_problems(), [])
        self.assertEqual({f: ver.changed_functions(f) for f in ("N", "S")}, ver.CHANGED_FUNCTIONS)

    def test_prompt_contract(self) -> None:
        shas = rn.assert_prompt_contract()
        self.assertEqual(shas["N/shallow"], shas["N/deep"])
        self.assertEqual(shas["S/shallow"], shas["S/deep"])
        self.assertNotEqual(shas["S/shallow_clear"], shas["S/shallow"])
        with self.assertRaises(ValueError):
            rn.build_system_prompt(rn.EXTRA_ARM, "N")
        for fam in rn.FAMILIES:
            prompt = rn.build_system_prompt("deep", fam)
            self.assertIn(rn.KEY_RULES[fam], prompt)
            self.assertNotIn("shallow", prompt)
        self.assertEqual(rn.make_policy("shallow", "N").workspace_tools.keys(), rn.make_policy("deep", "N").workspace_tools.keys())

    def test_host_path_scan_has_teeth(self) -> None:
        self.assertEqual(ver.host_path_hits("write to /tmp or /work/tools"), [])
        self.assertTrue(ver.host_path_hits("see /" + "home/someone/repo"))


class TestVerifierSolvers(unittest.TestCase):
    def test_road_solver_modes(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            (d / "nodes.csv").write_text("node_id,x,y,crs\nA,16.0,48.0,EPSG:4326\nB,16.001,48.0,EPSG:4326\nC,16.002,48.0,EPSG:4326\n")
            # A->B (w1), B->C direct (w2), B->D->C detour (w3)
            (d / "edges.csv").write_text(
                "edge_id,u,v,way_id,length_m,highway,direction\n0,A,B,w1,100,r,forward\n1,B,C,w2,100,r,forward\n"
                "2,B,D,w3,200,r,forward\n3,D,C,w3,200,r,forward\n")
            head = "relation_id,kind,restriction,from_way,via_node,to_way\n"
            (d / "restrictions_parsed.csv").write_text(head + "1,no,no_left_turn,w1,B,w2\n")
            net = ver.RoadNetwork(d)
            got = {m: net.solve(["A"], ["C", "B", "A"], 1000.0, m) for m in ("rule", "ignore", "overblock")}
            self.assertEqual(got, {"rule": [500.0, 100.0, 0.0], "ignore": [200.0, 100.0, 0.0], "overblock": [None, 100.0, 0.0]})
            self.assertEqual(net.solve(["A"], ["C"], 450.0, "rule"), [None])
            (d / "restrictions_parsed.csv").write_text(head + "1,only,only_straight_on,w1,B,w3\n")
            self.assertEqual(ver.RoadNetwork(d).solve(["A"], ["C"], 1000.0, "rule"), [500.0])
            self.assertEqual(net.snap([(16.0009, 48.0)]), ["B"])

    def test_transit_instants_on_transition_days(self) -> None:
        def at(mode: str, day: str, t: str) -> str:
            d = datetime.strptime(day, "%Y%m%d").date()
            placed = ver.place(d, ver._gtfs_seconds(t), ZoneInfo("Europe/Vienna"), mode, d, 0, 0)
            return datetime.fromtimestamp(placed[0], tz=timezone.utc).strftime("%d %H:%M") if placed else "dropped"

        self.assertEqual(at("rule", "20240331", "01:00:00"), "30 23:00")
        self.assertEqual(at("local_noon_minus_12h", "20240331", "01:00:00"), "31 00:00")
        self.assertEqual(at("midnight_utc_plus_seconds", "20240331", "04:00:00"), "31 03:00")
        # After the switch the clock reading is right again.
        self.assertEqual(at("rule", "20240331", "04:00:00"), at("local_clock", "20240331", "04:00:00"))
        self.assertEqual((at("rule", "20240331", "00:03:00"), at("local_clock", "20240331", "00:03:00")), ("30 22:03", "30 23:03"))
        self.assertEqual(at("local_clock_drop_nonexistent", "20240331", "02:30:00"), "dropped")
        for mode in ("rule", *ver.S_WRONG[:6]):
            self.assertEqual(at(mode, "20240324", "04:00:00"), "24 03:00")

    def test_generator_and_verifier_agree_on_every_method(self) -> None:
        """Two separate implementations: time zone aware datetimes in the generator, whole seconds in the verifier."""
        self.assertEqual(set(transit.WRONG_ORIGINS), set(ver.S_WRONG) - {"local_noon_minus_12h/late_utc"})
        self.assertEqual((len(transit.WRONG_ORIGINS), len(transit.SKIPPED_STEPS)), (10, 11))
        self.assertEqual(set(transit.SKIPPED_STEPS), set(ver.S_SKIPS))

        def verdict(mode: str, d: date, s: int, tz: ZoneInfo, target: date, t0: datetime, t1: datetime) -> bool:
            origin, on_day, before, left_out = ver.SKIP_RULES.get(mode, (mode, (True, True), (True, True), ""))
            if left_out == ("target" if d == target else "previous"):
                return False
            got = ver.place(d, s, tz, origin, target, int(t0.timestamp()), int(t1.timestamp()))
            use_lo, use_hi = on_day if d == target else before
            return got is not None and (not use_lo or got[1] <= got[0]) and (not use_hi or got[0] < got[2])

        for name, days in (("Europe/Vienna", ("20240331", "20241027", "20240324")), ("Europe/Helsinki", ("20250330", "20251026")),
                           ("Australia/Melbourne", ("20241006", "20240407", "20240929"))):
            tz = ZoneInfo(name)
            for text in days:
                day = datetime.strptime(text, "%Y%m%d").date()
                t0 = transit.service_day_anchor_utc(day, name)[0] + timedelta(minutes=41)
                t1 = t0 + timedelta(minutes=230)
                for d, minutes in ((day, range(0, 420, 3)), (day - timedelta(days=1), range(1440, 1860, 3))):
                    for m in minutes:
                        for mode in transit.METHODS:
                            self.assertEqual(transit.counts_event(mode, d, m * 60, tz, day, t0, t1),
                                             verdict(mode, d, m * 60, tz, day, t0, t1), (name, text, d, m, mode))


class TestVerifierModes(unittest.TestCase):
    """Table of seeds and dates, and the blind check of a finished pool."""

    def test_seeds_and_dates_of_the_offline_pool(self) -> None:
        from benchmarks import gen_rq2_rns as g

        pairs = [{"pair_id": f"S{k + 1:03d}", "position": k + 1, "seed": 7260 + k, "city": c,
                  "service_date_active": g._discover_dst_dates(g.CITY_TZ[c], 2029, 2032)[k // 4][0]}
                 for k, c in enumerate(gen.CITIES * 8)]
        bad, shown = ver.seed_dates(pairs)
        self.assertEqual((bad, shown.count("，"), shown[:27]), ([], 31, "S001 7260 vienna 20290325，S"))
        pairs[5]["seed"] = 7270
        self.assertEqual(len(ver.seed_dates(pairs)[0]), 1)

    PAIRS = [{"family": "N", "pair_id": f"N{i}", "median_distance_ratio": 1.0} for i in range(32)] + [
        {"family": "S", "pair_id": f"S{i}", "city": "vienna", "service_date_active": f"d{i}"} for i in range(32)]

    @staticmethod
    def checked(pair: dict) -> dict:
        """What `check_pair` returns for a pair without fault."""
        ok = {f"{r}/{m}": True for r in ("active", "twin") for m in ("rule", "deep")}
        if pair["family"] == "N":
            ok.update({"active/ignore": False, "twin/ignore": True, "twin/overblock": True})
        else:
            ok.update({f"{r}/{m}": r == "twin" for r in ("active", "twin") for m in ver.S_WRONG})
            ok.update({f"{r}/{m}": False for r in ("active", "twin") for m in ver.S_SKIPS})
        return {"family": pair["family"], "ok": ok, "io": [], "shared": [], "s_data": []}

    def test_every_requirement_of_the_blind_check_can_fail(self) -> None:
        want = {"N": 32, "S": 32}
        good = [self.checked(p) for p in self.PAIRS]
        self.assertTrue(all(k == n for k, n in ver.blind_summary(self.PAIRS, good, want).values()))

        def failing(i: int, change: dict | None, pairs: list[dict] = self.PAIRS) -> list[str]:
            rows = copy.deepcopy(good)
            rows[i] = None if change is None else {**rows[i], **change, "ok": {**rows[i]["ok"], **change.get("ok", {})}}
            return [name for name, (k, n) in ver.blind_summary(pairs, rows, want).items() if k != n]

        for i, change, word in [
            (0, {"ok": {"twin/deep": False}}, "路网：两种工具"), (0, {"ok": {"active/ignore": True}}, "忽略限制"),
            (0, {"ok": {"twin/overblock": False}}, "全部禁行"), (0, {"shared": ["x"]}, "路网：两版工具的共同输出"),
            (40, {"ok": {"active/rule": False}}, "公交：两种工具"), (40, {"ok": {f"active/{ver.S_WRONG[3]}": True}}, "错误的起点"),
            (40, {"ok": {f"twin/{ver.S_SKIPS[2]}": True}}, "省步骤"), (40, {"io": ["x"]}, "公交：两版工具的共同输出"), (40, {"s_data": ["x"]}, "逐枢纽"),
        ]:
            names = failing(i, change)
            self.assertEqual(len(names), 1, change)
            self.assertIn(word, names[0])
        self.assertEqual(len(failing(40, None)), 5)  # a pair that could not be checked meets nothing
        self.assertEqual(len(failing(0, {}, [{**self.PAIRS[0], "median_distance_ratio": 1.2}, *self.PAIRS[1:]])), 1)
        self.assertEqual(len(failing(0, {}, [*self.PAIRS[:-1], {**self.PAIRS[-1], "service_date_active": "d0"}])), 1)

    def test_blind_check_shows_numbers_only_and_leaves_a_receipt(self) -> None:
        def check(job: tuple) -> dict:
            if job[1]["pair_id"] == broken:
                print("SECRET-1")
                raise RuntimeError("SECRET-2 answer {'HUB_01': 7}")
            return self.checked(job[1])

        def run() -> tuple[int, str]:
            out = io.StringIO()
            with mock.patch.object(ver, "ProcessPoolExecutor", ThreadPoolExecutor), mock.patch.object(ver, "check_pair", check), \
                    contextlib.redirect_stdout(out):
                return ver.run_blind_check(pool, pool / "work", 1), out.getvalue()

        with tempfile.TemporaryDirectory() as td:
            pool = Path(td)
            instances = [{"case": f"{p['pair_id']}_{x}"} for p in self.PAIRS for x in "pq"]
            for m in instances:
                for rel in ("input/prompt.md", "hidden/truth.json"):
                    (pool / m["case"] / rel).parent.mkdir(parents=True)
                    (pool / m["case"] / rel).write_text(m["case"])
            write_pool(pool, "formal", instances, pairs=self.PAIRS)
            broken = "S3"
            with self.assertRaisesRegex(SystemExit, "receipt of the generator"):
                run()
            gate.write_generation_receipt(pool, {"id": 7, "url": "u", "published_at": "t"})
            code, text = run()
            self.assertEqual((code, (pool / gate.BLIND_CHECK_RECEIPT).exists()), (1, False))
            self.assertIn("不通过 | 公交：两种工具加独立求解器都得到存档答案 31/32", text)
            self.assertNotRegex(text, r"SECRET|HUB|S3|vienna")
            broken = ""
            # An item that is not the generated one: no receipt, and the solvers are not even started.
            for change in ("prompt", "truth", "added", "removed"):
                with changed_item(pool / "N5_q", change), mock.patch.object(ver, "blind_summary", side_effect=AssertionError("went on")):
                    code, text = run()
                self.assertEqual((code, (pool / gate.BLIND_CHECK_RECEIPT).exists()), (1, False), change)
                self.assertIn("不通过 | 题目文件与清单里的摘要逐一相同 127/128", text)
                self.assertNotRegex(text, r"N5|prompt|truth")
            code, text = run()
            self.assertEqual((code, text.count("不通过")), (0, 0))
            self.assertIn("通过 | 题目文件与清单里的摘要逐一相同 128/128", text)
            receipt = json.loads((pool / gate.BLIND_CHECK_RECEIPT).read_text())
            self.assertEqual((receipt["passed"], receipt["counts"]["pairs"]), (True, 64))
            self.assertEqual(receipt["pool_manifest_sha256"], gate.sha256_of(pool / "manifest.json"))
            # Another pool with the receipt of the old one is refused.
            (pool / "manifest.json").write_text(json.dumps({"mode": "v3_depth_formal", "pairs": self.PAIRS[1:]}))
            with self.assertRaisesRegex(SystemExit, "REFUSED"):
                run()


class TestSharedToolOutput(unittest.TestCase):
    """Both versions of a tool agree on every shared column: values, order and repeated rows."""

    def setUp(self) -> None:
        self._td = tempfile.TemporaryDirectory()
        self.addCleanup(self._td.cleanup)
        self.case = Path(self._td.name) / "case"

    def both(self, family: str, args: list[str]) -> dict[str, Path]:
        out = {d: Path(self._td.name) / "pair" / "role" / d for d in ("shallow", "deep")}
        for depth, folder in out.items():
            ver.run_tool(family, depth, self.case, folder, [a.replace("OUT", str(folder)) for a in args])
        return out

    def test_roads(self) -> None:
        def relation(kind: str) -> str:
            return ('<relation id="9"><member type="way" ref="10" role="from"/><member type="node" ref="2" role="via"/>'
                    f'<member type="way" ref="11" role="to"/><tag k="type" v="restriction"/><tag k="restriction" v="{kind}"/></relation>')

        roads = ("<osm>" + "".join(f'<node id="{i}" lat="{48 + i % 2 / 1000}" lon="{16 + i / 1000}"/>' for i in range(1, 6))
                 + '<way id="10"><nd ref="1"/><nd ref="2"/><tag k="highway" v="residential"/><tag k="oneway" v="yes"/></way>'
                 '<way id="11"><nd ref="2"/><nd ref="3"/><nd ref="4"/><tag k="highway" v="service"/></way>'
                 '<way id="12"><nd ref="2"/><nd ref="5"/><tag k="highway" v="primary"/><tag k="access" v="private"/></way>'
                 '<way id="13"><nd ref="5"/><nd ref="2"/><tag k="highway" v="primary"/></way>%s</osm>')
        self.case.mkdir()
        for relations, n in (("", None), (relation("only_right_turn"), 1), (relation("no_u_turn") + relation("only_straight_on"), 2)):
            (self.case / "roads.osm").write_text(roads % relations)
            shutil.rmtree(self.case.parent / "pair", ignore_errors=True)
            out = self.both("N", ["build", "roads.osm", "OUT", "--profile", "drive"])
            self.assertEqual(ver.shared_output_problems("N", out["shallow"], out["deep"]), [], relations)
            tables = [folder / "restrictions_parsed.csv" for folder in out.values()]
            self.assertEqual([len(ver._rows(t)) if t.exists() else None for t in tables], [n, n])
        tables[1].write_text("x")
        self.assertEqual(ver.shared_output_problems("N", out["shallow"], out["deep"]), ["pair: restrictions_parsed.csv"])

    def test_transit(self) -> None:
        feed = self.case / "feed"
        feed.mkdir(parents=True)
        for name, text in {
            "agency.txt": "agency_id,agency_name,agency_url,agency_timezone\nA,A,http://example.org,Europe/Vienna\n",
            "stops.txt": "stop_id,stop_name,stop_lat,stop_lon\nP,P,48,16\nQ,Q,48,16.1\nR,R,48,16.2\n",
            "routes.txt": "route_id,agency_id,route_short_name,route_type\nL,A,1,3\n",
            # Service X runs on weekdays but not on the 26th; Y runs on the 26th only, by exception.
            "calendar.txt": "service_id,monday,tuesday,wednesday,thursday,friday,saturday,sunday,start_date,end_date\n"
                            "X,1,1,1,1,1,1,1,20290301,20290331\n",
            "calendar_dates.txt": "service_id,date,exception_type\nX,20290326,2\nY,20290326,1\n",
            "trips.txt": "route_id,service_id,trip_id\nL,X,night\nL,X,day\nL,Y,extra\n",
            "stop_times.txt": "trip_id,arrival_time,departure_time,stop_id,stop_sequence\n"
                              "night,23:50:00,23:50:00,P,1\nnight,24:20:00,24:20:00,Q,2\nnight,25:40:00,25:40:00,R,3\n"
                              "day,08:00:00,08:00:00,P,1\nday,08:30:00,08:30:00,R,2\nextra,09:00:00,09:00:00,Q,1\nextra,09:10:00,09:10:00,R,2\n",
            "frequencies.txt": "trip_id,start_time,end_time,headway_secs,exact_times\nday,08:00:00,09:00:00,1200,1\n",
        }.items():
            (feed / name).write_text(text)
        base = ["departures", "feed", "--out", "OUT/departures.csv", "--stop-events", "OUT/stop_events.csv", "--date"]
        seen = {}
        for name, args in {"two days": ["20290325,20290326"], "with the day before": ["20290325", "--prev-day"],
                           "other zone": ["20290325", "--tz", "Australia/Melbourne"], "no service": ["20290401"]}.items():
            out = self.both("S", [*base, *args])
            self.assertEqual(ver.shared_output_problems("S", out["shallow"], out["deep"]) if name != "no service" else [], [], name)
            seen[name] = ver._rows(out["shallow"] / "stop_events.csv")
            self.assertEqual(len(seen[name]), len(ver._rows(out["deep"] / "stop_events.csv")))
        self.assertEqual({r["trip_id"].split("@")[0].split("#")[0] for r in seen["two days"] if r["service_date"] == "2029-03-26"}, {"extra"})
        self.assertEqual({r["agency_timezone"] for r in seen["other zone"]}, {"Australia/Melbourne"})
        self.assertEqual({r["service_date"] for r in seen["with the day before"]}, {"2029-03-24", "2029-03-25"})
        # The deep tool is the reference tool of the earlier studies except for the spelling of the date.
        reference = self.case / "reference"
        reference.mkdir()
        args = [a.replace("OUT", str(reference)) for a in [*base, "20290325", "--prev-day"]]
        printed = subprocess.run([sys.executable, "-B", str(REPO_ROOT / "tools_rq2/gtfs_service.py"), *args], cwd=self.case,
                                 capture_output=True, text=True, check=True).stdout
        out = self.both("S", [*base, "20290325", "--prev-day"])
        self.assertIn("date=20290325 (prev=0)", printed)
        for name in ("departures.csv", "stop_events.csv"):
            old = ver._rows(reference / name)
            self.assertTrue(old)
            self.assertEqual([{**r, "service_date": r["service_date"].replace("-", "")} for r in ver._rows(out["deep"] / name)], old)
        self.assertEqual(seen["no service"], [])


class TestGenerator(unittest.TestCase):
    def test_seed_plan(self) -> None:
        gen.register_runtime_bands()
        formal, pilot = gen.MODE_SPECS["formal"], gen.MODE_SPECS["pilot"]
        self.assertEqual((formal["n_seeds"][0], formal["n_seeds"][-1], len(formal["n_seeds"])), (7840, 7871, 32))
        self.assertEqual((formal["s_seeds"][0], formal["s_seeds"][-1], len(formal["s_seeds"])), (7872, 7903, 32))
        self.assertEqual((formal["backups"][0], formal["backups"][-1]), (7904, 7999))
        used = [s for m in (pilot, formal) for k in ("n_seeds", "s_seeds", "backups") for s in m[k]]
        # Transit seeds of the earlier pilots (7824..7827, 7829..7832) and the rejected road seed 7822 are not used again.
        self.assertEqual(sorted(used), [7820, 7821, 7823, 7828, *range(7833, 8000)])
        self.assertEqual((pilot["n_seeds"], pilot["s_seeds"], pilot["s_ch_occ"]),
                         ([7820, 7821, 7828, 7823], [7833, 7834, 7835, 7836], [2, 3, 2, 2]))
        self.assertEqual(pilot["backups"], [7837, 7838, 7839])
        from benchmarks import gen_rq2_rns as g

        got = [g._discover_dst_dates(g.CITY_TZ[c], *gen.YEAR_KEYS["v3_depth_pilot"])[o] for c, o in zip(gen.CITIES, pilot["s_ch_occ"])]
        self.assertEqual(got, [("20340326", "spring"), ("20341029", "fallback"), ("20340326", "spring"), ("20340402", "fallback")])
        for s in used:
            registry.assert_seed_band(s, gen.SEED_BAND)
        self.assertEqual(len(gen.planned_cases("formal")), 128)
        self.assertEqual(len({c["case"] for c in gen.planned_cases("formal")}), 128)

    def test_case_names_do_not_reveal_the_role(self) -> None:
        suffix = {c["role"]: Counter() for c in gen.planned_cases("formal")}
        for c in gen.planned_cases("formal"):
            suffix[c["role"]][c["case"][-1]] += 1
            self.assertNotRegex(c["case"], r"active|twin")
        for role in ("active", "twin"):
            self.assertGreaterEqual(min(suffix[role]["p"], suffix[role]["q"]), 16)

    def test_modes_are_gated(self) -> None:
        stop = mock.patch.object(gen, "_run_rounds", side_effect=AssertionError("gate let generation start"))
        with tempfile.TemporaryDirectory() as td, stop:
            out = Path(td) / "x"
            for mode in ("pilot", "formal"):
                with self.assertRaisesRegex(SystemExit, "REFUSED"):
                    gen.generate(mode, out)
            for mode in gen.OFFLINE_MODES:
                with self.assertRaisesRegex(SystemExit, "below /tmp"):
                    gen.generate(mode, Path("/nonexistent/pool"))
            self.assertFalse(out.exists())

    def test_every_module_of_runner_and_analysis_is_frozen(self) -> None:
        self.assertIn("analyze_rq2_confirmatory.py", gate.FROZEN_PATHS)
        code = ("import sys, run_rq2_v3_depth, analyze_rq2_v3_depth\n"
                "print('\\n'.join(str(m.__file__) for m in list(sys.modules.values()) if getattr(m, '__file__', None)))")
        out = subprocess.run([sys.executable, "-B", "-c", code], cwd=REPO_ROOT, capture_output=True, text=True, check=True).stdout
        paths = [Path(x).resolve() for x in out.splitlines()]
        used = {str(x.relative_to(REPO_ROOT)) for x in paths if x.is_relative_to(REPO_ROOT) and x.name != "__init__.py"}
        self.assertIn("run_rq2_v3_depth.py", used)
        self.assertEqual(used - set(gate.FROZEN_PATHS), set())

    def test_manifest_records_the_city_road_files(self) -> None:
        from benchmarks import gen_rq2_rns as g

        with tempfile.TemporaryDirectory(dir="/tmp") as td:
            cache, pool = Path(td) / "cities", Path(td) / "pool"
            for c in gen.CITIES:
                (cache / c).mkdir(parents=True)
                (cache / c / "roads.osm").write_text(f"<osm city='{c}'/>")
            with mock.patch.object(g, "CACHE_CITIES", cache), mock.patch.object(gen, "_run_rounds", return_value=[]), \
                    mock.patch.object(registry, "assert_zero_overlap", return_value={}), \
                    contextlib.redirect_stdout(io.StringIO()):
                gen.generate("offline-check", pool)
            manifest = json.loads((pool / "manifest.json").read_text())
        want = {c: hashlib.sha256(f"<osm city='{c}'/>".encode()).hexdigest() for c in gen.CITIES}
        self.assertEqual(manifest["city_osm_sha256"], want)

    def test_manifest_records_every_file_of_every_item(self) -> None:
        """Pilot and formal mode, with made-up items in place of generated ones."""
        spec = {"seed_band": "rq2_confirmatory", "n_seeds": [], "s_seeds": [7260], "backups": [], "spring_fallback": None}

        def built(_job, jobs: list[dict], _backups, staging: Path, _workers: int) -> list[dict]:
            out = []
            for j in jobs:
                for role in ("active", "twin"):
                    case = staging / role / "x"
                    for rel in ("input/prompt.md", "input/data/feeds/a/trips.txt", "hidden/truth.json", "hidden/meta.json", "hidden/audit.json"):
                        (case / rel).parent.mkdir(parents=True, exist_ok=True)
                        (case / rel).write_text(json.dumps({"case": "x", "role": role}))
                meta = {"case": "x", "city": "vienna", "rq2_family": "S", "window": []}
                out.append({**j, "info": {}, "seeds_tried": [{}], "active": meta, "twin": meta,
                            "active_dir": str(staging / "active/x"), "twin_dir": str(staging / "twin/x")})
            return out

        release = {"id": 7, "url": "u", "published_at": "2027-01-01T00:00:00Z"}
        for mode in ("pilot", "formal"):
            with tempfile.TemporaryDirectory(dir="/tmp") as td, mock.patch.dict(gen.MODE_SPECS, {mode: {**gen.MODE_SPECS[mode], **spec}}), \
                    mock.patch.object(gen, "_run_rounds", built), mock.patch.object(gen, "city_osm_sha256", return_value={}), \
                    mock.patch.object(gen, "check_release", return_value=({"timezones": {"origins_sha256": "0"}}, release)), \
                    mock.patch.object(gen, "check_timezones", return_value={"origins_sha256": "0"}), \
                    mock.patch.object(registry, "assert_zero_overlap", return_value={}), contextlib.redirect_stdout(io.StringIO()):
                pool = Path(td) / "pool"
                gen.generate(mode, pool, allow_pilot=True, allow_formal=True)
                rows = json.loads((pool / "manifest.json").read_text())["instances"]
                self.assertEqual(len(rows), 2)
                for m in rows:
                    on_disk = {str(p.relative_to(pool / m["case"])): gate.sha256_of(p) for p in (pool / m["case"]).rglob("*") if p.is_file()}
                    self.assertEqual((m["files"], len(on_disk)), (on_disk, 5))
                # The names inside `truth.json` were changed before the digest was taken.
                self.assertEqual(json.loads((pool / rows[0]["case"] / "hidden/truth.json").read_text())["case"], rows[0]["case"])
                self.assertEqual((pool / gate.GENERATION_RECEIPT).exists(), mode == "formal")

    def test_changed_files_of_an_item_are_found(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            pool = Path(td)
            case = pool / "c1"
            for rel in ("input/prompt.md", "input/data/a.csv", "hidden/truth.json"):
                (case / rel).parent.mkdir(parents=True, exist_ok=True)
                (case / rel).write_text(rel)
            m = [{"case": "c1", "files": gate.item_files(case)}]
            self.assertEqual(set(m[0]["files"]), {"input/prompt.md", "input/data/a.csv", "hidden/truth.json"})
            for change, name in (("prompt", "input/prompt.md is changed"), ("truth", "hidden/truth.json is changed"),
                                 ("added", "input/data/new.txt is new"), ("removed", "input/prompt.md is missing")):
                with changed_item(case, change):
                    self.assertEqual(gate.changed_item_files(pool, m), {"c1": [name]})
                    self.assertEqual(gate.changed_item_files(pool, m, "input"), {} if change == "truth" else {"c1": [name]})
                    with self.assertRaisesRegex(SystemExit, f"REFUSED: 1 items.*\nc1: {name}"):
                        gate.require_item_files(pool, m)
            gate.require_item_files(pool, m)
            # A link with the right content, a file next to `input/`, an item without digests, an item that is gone.
            (case / "input/data/a.csv").rename(pool / "elsewhere")
            (case / "input/data/a.csv").symlink_to(pool / "elsewhere")
            self.assertEqual(gate.changed_item_files(pool, m), {"c1": ["input/data/a.csv is changed"]})
            (case / "note.txt").write_text("x")
            self.assertIn("note.txt is new", gate.changed_item_files(pool, m)["c1"])
            self.assertIn("input/prompt.md is new", gate.changed_item_files(pool, [{"case": "c1"}])["c1"])
            self.assertEqual(gate.changed_item_files(pool, [{"case": "c2"}]), {"c2": ["the manifest records no files"]})
            self.assertEqual(len(gate.changed_item_files(pool, [{**m[0], "case": "c2"}])["c2"]), 3)

    def test_distance_matching(self) -> None:
        ref = [1000.0, 1050.0, 2000.0, 3000.0, 2950.0]
        same = {n: list(ref) for n in ("noacc", "strict", "undir", "allhw")}
        d = {"ref": ref, **same, "undir": [1000.0, 500.0, 2000.0, 3000.0, 2950.0]}
        # Inside the caliper the rule-sensitive candidate (index 1) beats the closer one (index 0).
        self.assertEqual(gen.match_by_distance(d, [0, 1, 2, 3, 4], [1000.0, 3000.0]), [1, 3])
        self.assertEqual(gen.match_by_distance(d, [0, 2], [2500.0, 900.0]), [2, 0])
        self.assertIsNone(gen.match_by_distance(d, [0], [1000.0, 1000.0]))

    def test_backup_seed_order(self) -> None:
        b = gen.BackupSeeds(list(range(7160, 7200)), by_city=True)
        self.assertEqual([b.next(1), b.next(2), b.next(1), b.next(4)], [7160, 7161, 7164, 7163])
        shared = gen.BackupSeeds([1, 2], by_city=False)
        self.assertEqual([shared.next(3), shared.next(1)], [1, 2])
        with self.assertRaisesRegex(RuntimeError, "exhausted"):
            shared.next(1)

    def test_backup_seeds_ascend_and_generation_stops_when_they_run_out(self) -> None:
        for mode in ("pilot", "formal"):
            spec = gen.MODE_SPECS[mode]
            self.assertEqual((spec["backups"], spec["backup_by_city"]), (sorted(spec["backups"]), False))
        good: set[int] = set()

        def job(j: dict) -> dict:
            return {**j, "ok": j["seed"] in good, "reason": "x"}

        jobs = [{"family": "S", "position": p, "seed": 100 + p, "staging": ""} for p in (1, 2, 3)]
        with mock.patch.object(gen, "ProcessPoolExecutor", ThreadPoolExecutor):
            good |= {102, 201, 202}
            done = gen._run_rounds(job, jobs, gen.BackupSeeds([200, 201, 202], by_city=False), Path("/x"), 2)
            # Positions 1 and 3 fail first and draw 200 and 201; position 1 fails again and draws 202.
            self.assertEqual([[t["seed"] for t in d["seeds_tried"]] for d in done], [[101, 200, 202], [102], [103, 201]])
            good -= {202}
            with self.assertRaisesRegex(RuntimeError, "exhausted at position 1; stop and report, do not relax"):
                gen._run_rounds(job, jobs, gen.BackupSeeds([200, 201, 202], by_city=False), Path("/x"), 2)

    def test_road_profiles(self) -> None:
        def points(path: Path, xs: list[float]) -> None:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps({"features": [{"geometry": {"coordinates": [x, 48.0]}} for x in xs]}))

        with tempfile.TemporaryDirectory() as td:
            osm = Path(td) / "roads.osm"
            osm.write_text(
                "<osm>" + "".join(f'<node id="{i}" lat="48.0" lon="{16 + i / 1000}"/>' for i in range(6))
                # 0 - 1 - 2 - 3 two-way, 4 - 5 on its own
                + "".join(f'<way id="1{a}"><nd ref="{a}"/><nd ref="{a + 1}"/><tag k="highway" v="residential"/></way>' for a in (0, 1, 2, 4))
                + '<relation id="9"><member type="way" ref="10" role="from"/><member type="node" ref="1" role="via"/>'
                '<member type="way" ref="11" role="to"/><tag k="type" v="restriction"/><tag k="restriction" v="no_straight_on"/></relation></osm>')
            cases = {r: Path(td) / r for r in ("active", "twin")}
            for role, targets in (("active", [16.0, 16.001, 16.004]), ("twin", [16.002, 16.003, 16.002])):
                points(cases[role] / "input/data/depots.geojson", [16.0 if role == "active" else 16.001])
                points(cases[role] / "input/data/targets.geojson", targets)
            got = gen.road_profiles(osm, cases, crs="EPSG:32633", cutoff=5000.0)
        step = 74.4  # metres between two nodes
        self.assertEqual((got["active"]["n_targets"], got["active"]["n_reachable"], got["active"]["median_edges_on_path"]), (3, 2, 0.5))
        self.assertAlmostEqual(got["active"]["distance_m"]["median"], step / 2, delta=1)
        self.assertEqual((got["twin"]["n_reachable"], got["twin"]["median_edges_on_path"]), (3, 1.0))
        self.assertAlmostEqual(got["twin"]["distance_m"]["p90"], step * 1.8, delta=1)


class TestTransitItems(unittest.TestCase):
    """New transit items from burned seeds: one spring and one autumn pair."""

    JOBS = {"spring": (1, 7260, 0), "fallback": (1, 7260, 1)}  # kind -> (position, seed, which transition day)

    def setUp(self) -> None:
        self._td = tempfile.TemporaryDirectory(dir="/tmp")
        self.addCleanup(self._td.cleanup)
        self.base = Path(self._td.name)
        catcher = warnings.catch_warnings()
        catcher.__enter__()
        self.addCleanup(catcher.__exit__, None, None, None)
        warnings.simplefilter("ignore", ResourceWarning)  # unclosed files in the frozen generator

    def job(self, kind: str, name: str) -> dict:
        position, seed, occurrence = self.JOBS[kind]
        return gen._s_pair_job({"family": "S", "position": position, "seed": seed, "seed_band": "rq2_confirmatory",
                                "year_key": "v3_depth_offline", "ch_occ": occurrence, "staging": str(self.base / name)})

    def test_all_conditions_hold_on_a_spring_and_an_autumn_pair(self) -> None:
        for kind in self.JOBS:
            ok = self.job(kind, kind)
            self.assertTrue(ok["ok"], ok.get("reason"))
            info = ok["info"]
            self.assertEqual((info["dst_kind"], "early_trips_per_hub" in info), (kind, False))
            self.assertTrue(32 <= info["window_start_min"] <= 56 and 216 <= info["window_length_min"] <= 264)
            self.assertGreaterEqual(info["hub_redraws"], 0)
            truths = []
            for role in ("active", "twin"):
                case = Path(ok[f"{role}_dir"])
                truth = json.loads((case / "hidden/truth.json").read_text())["answer"]
                truths.append(truth)
                # Count again with the solver of the verifier, from the real output of both command-line tools.
                folders = {}
                for depth in ("shallow", "deep"):
                    folders[depth] = self.base / f"{kind}_{role}_{depth}"
                    ver.run_tool("S", depth, case, folders[depth], ver.transit_tool_args(case, folders[depth]))
                answers = {m: ver.transit_answer(folders["shallow"], case, m) for m in ver.MODES["S"]}
                self.assertEqual(answers["rule"], truth)
                self.assertEqual(ver.transit_answer(folders["deep"], case, "deep"), truth)
                self.assertEqual(ver.transit_problems(case, role, folders["shallow"], answers), [])
                for m in ver.S_WRONG:
                    self.assertEqual(answers[m] == truth, role == "twin", (kind, role, m))
                self.assertTrue(all(answers[m] != truth for m in ver.S_SKIPS))
                self.assertEqual({m for m in ver.S_EQUIVALENT if answers[m] == truth}, set(ver.S_EQUIVALENT))
                self.assertEqual(ver.shared_output_problems("S", folders["shallow"], folders["deep"]), [])
                sealed = json.loads((case / "hidden" / transit.LOCAL_CLOCK_FILE).read_text())["values"]
                self.assertEqual(sealed, answers["local_clock"])
                self.assertEqual(sealed == answers["midnight_utc_plus_seconds"], role == "twin")
            self.assertEqual(truths[0], truths[1])

    def test_refuses_the_old_window_and_missing_trips_outside_it(self) -> None:
        real_hub, real_write = transit.draw_hub, transit.write_item

        def inside_only(rng, a, b, spring):
            h = real_hub(rng, a, b, spring)
            return {**h, **{k: [m for m in h[k] if a <= m < b] for k in ("d", "prev")}}

        def write_without_outside(dst, plan, day, city, seed):
            hubs = [{**h, **{k: [m for m in h[k] if plan["start"] <= m < plan["end"]] for k in ("d", "prev")}} for h in plan["hubs"]]
            return real_write(dst, {**plan, "hubs": hubs}, day, city, seed)

        for kind in self.JOBS:
            with mock.patch.multiple(transit, START_MIN=(15, 15), LENGTH_MIN=(210, 210)):
                old = self.job(kind, f"{kind}_old")
            self.assertFalse(old["ok"])
            with mock.patch.object(transit, "draw_hub", inside_only):
                bare = self.job(kind, f"{kind}_bare")
            self.assertFalse(bare["ok"])
            self.assertIn("no valid hub", bare["reason"])
            # The check on the written files refuses it as well, whatever the plan said.
            with mock.patch.object(transit, "write_item", write_without_outside):
                cut = self.job(kind, f"{kind}_cut")
            self.assertFalse(cut["ok"])
            self.assertIn("no_window gives the right count", cut["reason"])

    def test_the_old_window_alone_is_refused_for_its_fixed_interval(self) -> None:
        # Same old window, but with boundary trips that respect the GTFS hours of their service day.
        real_hub = transit.draw_hub

        def legal_hours(rng, a, b, spring):
            h = real_hub(rng, a, b, spring)
            return {**h, "d": sorted({max(m, 1) for m in h["d"]})}

        with mock.patch.multiple(transit, START_MIN=(15, 15), LENGTH_MIN=(210, 210), draw_hub=legal_hours):
            spring = self.job("spring", "legal")
        self.assertFalse(spring["ok"])
        self.assertIn("old_fixed_interval_0015_0345", spring["reason"])

    def test_edge_and_previous_day_checks(self) -> None:
        ok = self.job("fallback", "edges")
        case = Path(ok["active_dir"])
        dst, meta = case / "input/data", json.loads((case / "hidden/meta.json").read_text())
        day, window = datetime.strptime(meta["service_date"], "%Y%m%d").date(), tuple(meta["window"][1:3])
        self.assertEqual(transit.file_problems(dst, window, day), [])
        hubs = transit.hubs_of(dst)
        first = next(e for e in transit.raw_events(dst, day) if (e[0], e[1]) in hubs and e[2] == day)
        instant = transit._rule(first[2], first[4]) + timedelta(seconds=first[3])
        moved = (instant.strftime("%Y-%m-%dT%H:%M:%SZ"), window[1])
        self.assertIn("a departure falls on a window edge", transit.file_problems(dst, moved, day))
        # Asked about the next day, today's early departures are "previous day before 24:00:00".
        self.assertTrue(any("before 24:00:00" in p for p in transit.file_problems(dst, window, day + timedelta(days=1))))

    def test_prompt_is_word_for_word_the_old_one(self) -> None:
        from benchmarks import gen_rq2_rns as g

        gen.register_runtime_bands()
        with contextlib.redirect_stdout(io.StringIO()):
            old = g._build_s_single(self.base / "frozen", 1, 7260, "rq2_confirmatory", "vienna", 3, year_key="v3_depth_offline", ch_occ=0)
        text = (self.base / "frozen" / old["case"] / "input/prompt.md").read_text()
        self.assertEqual(text, transit.PROMPT.format(start=old["window"][1], end=old["window"][2]).strip() + "\n")
        new = self.job("spring", "new")
        got = (Path(new["active_dir"]) / "input/prompt.md").read_text()
        self.assertEqual(got.replace(new["active"]["window"][1], "A").replace(new["active"]["window"][2], "B"),
                         text.replace(old["window"][1], "A").replace(old["window"][2], "B"))

    def test_ids_do_not_reveal_the_role_of_a_trip(self) -> None:
        case = Path(self.job("spring", "ids")["active_dir"])
        for feed in ("op_alpha", "op_beta"):
            for r in transit._csv(case / "input/data/feeds" / feed / "trips.txt"):
                self.assertRegex(r["trip_id"], r"^T\d\d_\d\d$")
                self.assertRegex(r["service_id"], r"^S\d$")

    def test_repeating_the_pilot_leaves_the_first_pilot_untouched(self) -> None:
        """Burned seeds stand in for the pilot seeds; the pilot pool itself is never generated in a test."""
        self.assertEqual({m: d.name for m, d in gen.DEFAULT_OUT_DIRS.items()}, {"pilot": "instances_pilot_s3", "formal": "instances_formal"})
        root = self.base / "runs"
        for name in ("instances_pilot/v3d_s_001/input", "pilot/qwen4", "instances_pilot_s2/v3d_s_001/input", "pilot_s2/qwen4"):
            (root / name).mkdir(parents=True)
            (root / name / "keep.txt").write_text(name)

        def digest() -> dict[str, tuple[bytes, int]]:
            return {str(p.relative_to(root)): (p.read_bytes(), p.stat().st_mtime_ns) for p in sorted(root.rglob("*"))
                    if p.is_file() and "_s3" not in str(p)}

        before = digest()
        burned = {**gen.MODE_SPECS["pilot"], "seed_band": "rq2_confirmatory", "n_seeds": [], "s_seeds": [7260, 7261, 7262, 7263],
                  "backups": [7264], "year_key": "v3_depth_offline", "burned_suites": ("rq2_rns_confirmatory_7000",)}
        out = {"pilot": root / "instances_pilot_s3"}
        with mock.patch.dict(gen.MODE_SPECS, pilot=burned), mock.patch.dict(gen.DEFAULT_OUT_DIRS, out), \
                mock.patch.object(gen, "city_osm_sha256", return_value={}), \
                mock.patch.object(gen, "check_timezones", return_value={"origins_sha256": "0" * 64}) as zones, \
                contextlib.redirect_stdout(io.StringIO()):
            # No container is started here; check M of the verifier compares the real databases.
            self.assertEqual(gen.main(["--mode", "pilot", "--allow-pilot", "--workers", "2"]), 0)
            zones.assert_called_once()
            with self.assertRaisesRegex(FileExistsError, "not empty"):
                gen.generate("pilot", root / "instances_pilot", allow_pilot=True)
        self.assertEqual(digest(), before)
        manifest = json.loads((root / "instances_pilot_s3/manifest.json").read_text())
        self.assertEqual((manifest["n_pairs"], Counter(p["dst_kind"] for p in manifest["pairs"])), (4, {"spring": 2, "fallback": 2}))
        self.assertEqual({m["rq2_family"] for m in manifest["instances"]}, {"S"})
        self.assertEqual(gate.changed_item_files(root / "instances_pilot_s3", manifest["instances"]), {})
        self.assertTrue(all({"input/prompt.md", "input/data/hub_crosswalk.csv", "hidden/truth.json", f"hidden/{transit.LOCAL_CLOCK_FILE}"}
                            <= m["files"].keys() for m in manifest["instances"]))
        self.assertEqual(rn.RUN_NAMES["pilot"], "pilot_s3")


class TestPublication(unittest.TestCase):
    """Generator and runner start in formal mode only from the published, frozen commit."""

    def setUp(self) -> None:
        self._td = tempfile.TemporaryDirectory()
        self.addCleanup(self._td.cleanup)
        self.repo, self.pub = Path(self._td.name) / "repo", Path(self._td.name) / "pub"
        self.pub.mkdir()
        for rel in gate.FROZEN_PATHS:
            (self.repo / rel).parent.mkdir(parents=True, exist_ok=True)
            (self.repo / rel).write_text(rel)
        rows = "".join(f"| `{r}` | x | `{hashlib.sha256(r.encode()).hexdigest()}` |\n" for r in gate.FROZEN_PATHS)
        (self.repo / gate.PREREG_DOC).parent.mkdir(parents=True, exist_ok=True)
        (self.repo / gate.PREREG_DOC).write_text(rows)
        self.git("init", "-q")
        self.commit()
        files = {r: gate.sha256_of(self.repo / r) for r in (gate.PREREG_DOC, *gate.FROZEN_PATHS)}
        self.frozen = self.pub / gate.FREEZE_MANIFEST
        self.head = subprocess.run(["git", "-C", str(self.repo), "rev-parse", "HEAD"], check=True, capture_output=True, text=True).stdout.strip()
        self.frozen.write_text(json.dumps({"files": files, "git_commit": self.head}))
        self.record = self.pub / "release.json"
        self.publish()

    def git(self, *args: str) -> None:
        subprocess.run(["git", "-C", str(self.repo), "-c", "user.name=t", "-c", "user.email=t@example.org",
                        "-c", "commit.gpgsign=false", *args], check=True, capture_output=True)

    def commit(self) -> None:
        self.git("add", "-A")
        self.git("commit", "-qm", "x", "--allow-empty")

    def publish(self, **change) -> None:
        self.record.write_text(json.dumps({
            "id": 7, "html_url": f"https://github.com/o/r/releases/tag/{gate.TAG_NAME}", "tag_name": gate.TAG_NAME, "draft": False,
            "published_at": "2027-01-01T00:00:00Z",
            "assets": [{"name": gate.FREEZE_MANIFEST, "digest": f"sha256:{gate.sha256_of(self.frozen)}"}], **change,
        }))

    def check(self, *, now: str = "2027-01-02T00:00:00+00:00", record: Path | None = None) -> dict:
        return gate.check_release(True, self.frozen, record or self.record, repo_root=self.repo, now=datetime.fromisoformat(now))[1]

    def test_tag_digests_and_tree(self) -> None:
        ready = gate.assert_v3_depth_prereg_ready
        with self.assertRaisesRegex(SystemExit, "does not exist"):
            ready(True, repo_root=self.repo)
        self.git("tag", gate.TAG_NAME)
        ready(True, repo_root=self.repo)
        with self.assertRaisesRegex(SystemExit, "allow-formal"):
            ready(False, repo_root=self.repo)
        (self.repo / "stray.txt").write_text("x")
        with self.assertRaisesRegex(SystemExit, "not clean"):
            ready(True, repo_root=self.repo)
        (self.repo / "stray.txt").unlink()
        (self.repo / gate.FROZEN_PATHS[0]).write_text("changed")
        with self.assertRaisesRegex(SystemExit, "mismatch"):
            ready(True, repo_root=self.repo)

    def test_accepts_the_published_commit_only(self) -> None:
        self.git("tag", gate.TAG_NAME)
        release = self.check()
        self.assertEqual((release["id"], release["published_at"]), (7, "2027-01-01T00:00:00Z"))
        self.assertEqual(release["freeze_manifest_sha256"], gate.sha256_of(self.frozen))
        with self.assertRaisesRegex(SystemExit, "not in the past"):
            self.check(now="2027-01-01T00:00:00+00:00")
        with self.assertRaisesRegex(SystemExit, "release-record"):
            gate.check_release(True, self.frozen, None, repo_root=self.repo)
        with self.assertRaisesRegex(SystemExit, "could not be read"):
            self.check(record=self.pub / "missing.json")
        for change, why in (({"assets": []}, "does not carry"), ({"draft": True}, "not the published Release"),
                            ({"assets": [{"name": gate.FREEZE_MANIFEST, "digest": "sha256:" + "0" * 64}]}, "does not carry"),
                            ({"tag_name": "prereg-other"}, "not the published Release"), ({"published_at": None}, "incomplete")):
            self.publish(**change)
            with self.assertRaisesRegex(SystemExit, why):
                self.check()
        self.publish()
        self.commit()  # same files, but the tag now points to an older commit
        with self.assertRaisesRegex(SystemExit, "but HEAD is"):
            self.check()

    def test_the_manifest_script_writes_what_the_gate_accepts(self) -> None:
        import make_v3_depth_manifest as mk

        real = mk._run

        def run(*cmd: str) -> str:
            return "sha256:aa sha256:bb" if cmd[0] == "podman" else real(*cmd)

        with mock.patch.object(mk, "_run", run), mock.patch.object(mk, "_dependencies", return_value={}), \
                mock.patch.object(gate, "check_timezones", return_value={}):
            manifest = mk.build_manifest(self.repo)
            self.assertEqual(set(manifest["files"]), {gate.PREREG_DOC, *gate.FROZEN_PATHS})
            self.assertEqual(manifest["sandbox_image"]["id"], "sha256:aa")
            self.frozen.write_text(json.dumps(manifest))
            self.git("tag", gate.TAG_NAME)
            self.publish()
            self.check()
            (self.repo / "extra").write_text("x")
            with self.assertRaisesRegex(SystemExit, "not clean"):
                mk.build_manifest(self.repo)
            (self.repo / gate.FROZEN_PATHS[0]).unlink()
            with self.assertRaisesRegex(SystemExit, f"missing:\n{gate.FROZEN_PATHS[0]}$"):
                mk.build_manifest(self.repo)
        for out in (REPO_ROOT / gate.FREEZE_MANIFEST, self.frozen):
            with mock.patch.object(mk, "build_manifest", side_effect=AssertionError("started")), self.assertRaisesRegex(SystemExit, "new file outside"):
                mk.main(["--out", str(out)])

    def test_every_listed_file_is_compared(self) -> None:
        self.git("tag", gate.TAG_NAME)
        files = json.loads(self.frozen.read_text())["files"]
        first = gate.FROZEN_PATHS[0]
        for change, why in ((dict(files, **{first: "0" * 64}), "mismatch"), ({k: v for k, v in files.items() if k != first}, "does not list"),
                            (dict(files, **{"no/such.py": "0" * 64}), "missing file"), (dict(files, **{"../pub/release.json": "0" * 64}), "missing file")):
            self.frozen.write_text(json.dumps({"files": change, "git_commit": self.head}))
            self.publish()
            with self.assertRaisesRegex(SystemExit, why):
                self.check()

    def test_the_freeze_manifest_names_the_present_commit(self) -> None:
        self.git("tag", gate.TAG_NAME)
        self.assertEqual(self.check()["commit"], self.head)
        good = json.loads(self.frozen.read_text())
        for change, why in (({**good, "git_commit": "0" * 40}, "written for commit 000000000000, but HEAD is"),
                            ({"files": good["files"]}, "incomplete .*git_commit")):
            self.frozen.write_text(json.dumps(change))
            self.publish()
            with self.assertRaisesRegex(SystemExit, why):
                self.check()

    def test_receipts_belong_to_one_pool_and_one_release(self) -> None:
        pool, release = self.pub / "pool", {"id": 7, "url": "u", "published_at": "2027-01-01T00:00:00Z"}
        pool.mkdir()
        (pool / "manifest.json").write_text("{}")
        with self.assertRaisesRegex(SystemExit, "receipt of the generator"):
            gate.require_receipts(pool, release)
        gate.write_generation_receipt(pool, release)
        with self.assertRaisesRegex(SystemExit, "receipt of the blind check"):
            gate.require_receipts(pool, release)
        gate.write_blind_check_receipt(pool, {"pairs": 64})
        got = gate.require_receipts(pool, release)
        self.assertEqual({r["pool_manifest_sha256"] for r in got.values()}, {gate.sha256_of(pool / "manifest.json")})
        with self.assertRaisesRegex(SystemExit, "another Release"):
            gate.require_receipts(pool, {**release, "id": 8})
        (pool / "manifest.json").write_text('{"other": 1}')
        with self.assertRaisesRegex(SystemExit, "belongs to another pool"):
            gate.require_receipts(pool, release)

    def test_generator_and_runner_ask_the_same_gate(self) -> None:
        stop = mock.patch.object(gen, "_run_rounds", side_effect=AssertionError("gate let generation start"))
        for refuse in ("tag points elsewhere", "no record"):
            err = SystemExit(f"REFUSED: {refuse}")
            with stop, mock.patch.object(gen, "check_release", side_effect=err), mock.patch.object(rn, "check_release", side_effect=err), \
                    mock.patch.object(rn, "evaluate_attempt", side_effect=AssertionError("gate let a run start")):
                with self.assertRaisesRegex(SystemExit, refuse):
                    gen.main(["--mode", "formal", "--allow-formal", "--out-dir", str(self.pub / "x")])
                with self.assertRaisesRegex(SystemExit, refuse):
                    rn.main(["--mode", "formal", "--allow-formal", "--profiles", "qwen4"])
        # The pilot does not ask it.
        with stop, mock.patch.object(gen, "check_release", side_effect=AssertionError), \
                mock.patch.object(gen, "check_timezones", side_effect=SystemExit("REFUSED: zones")):
            with self.assertRaisesRegex(SystemExit, "zones"):
                gen.main(["--mode", "pilot", "--allow-pilot", "--out-dir", str(self.pub / "x")])
        self.assertFalse((self.pub / "x").exists())

    def test_time_zone_databases_are_compared(self) -> None:
        def side(version: str, origins: dict[str, str]) -> dict:
            return {"version": version, "python": "3", "origins": origins}

        days = {f"{c} {y}-0{m}-01": f"{y}-0{m}" for c in "ab" for y in range(2029, 2033) for m in (3, 9)}
        zones = {"a": "Europe/Vienna", "b": "Europe/Berlin"}
        with mock.patch.object(gate.shutil, "which", return_value="/bin/podman"):
            with mock.patch.object(gate, "_origins", side_effect=[side("2026f", days), side("2026b", days)]):
                got = gate.check_timezones(zones)
            self.assertEqual((got["host_tzdata"], got["container_tzdata"], got["n_formal_days_equal"]), ("2026f", "2026b", 16))
            for other in (dict(days, **{"a 2031-03-01": "x"}), {k: v for k, v in days.items() if k != "b 2032-09-01"}):
                with mock.patch.object(gate, "_origins", side_effect=[side("2026f", days), side("2026b", other)]):
                    with self.assertRaisesRegex(SystemExit, "disagree"):
                        gate.check_timezones(zones)
        with mock.patch.object(gate.shutil, "which", return_value=None), self.assertRaisesRegex(SystemExit, "podman"):
            gate.check_timezones(zones)
        # The code that both sides run finds the days of the generator and the origins of the transit module.
        from benchmarks import gen_rq2_rns as g

        got = gate._origins([sys.executable, "-B"], {c: g.CITY_TZ[c] for c in gen.CITIES})["origins"]
        for city in gen.CITIES:
            tz = g.CITY_TZ[city]
            for day, _ in g._discover_dst_dates(tz, *gate.FORMAL_YEARS):
                d = datetime.strptime(day, "%Y%m%d").date()
                self.assertEqual(datetime.fromisoformat(got[f"{city} {d}"]), transit._rule(d, ZoneInfo(tz)))


class TestRunner(unittest.TestCase):
    def test_dry_run_counts(self) -> None:
        want = {"formal": (288, {"N": 128, "S": 128}, 32, 576), "pilot": (32, {"N": 16, "S": 16}, 0, 64)}
        for mode, exp in want.items():
            with contextlib.redirect_stdout(io.StringIO()) as buf:
                r = rn.dry_run(mode, list(an.MODELS), schedule_seed=1)
            self.assertEqual((r["per_model"], r["by_family"], r["extra"], r["total"]), exp)
            self.assertIn(str(exp[3]), buf.getvalue())

    def test_schedule_keeps_pairs_and_arms_together(self) -> None:
        cases = gen.planned_cases("formal")
        info = {c["case"]: c for c in cases}
        jobs = rn.build_schedule(cases, "formal", schedule_seed=3)
        self.assertEqual(jobs, rn.build_schedule(list(reversed(cases)), "formal", schedule_seed=3))
        order = list(dict.fromkeys(j[2] for j in jobs))
        self.assertEqual([j[2] for j in jobs], [c for c in order for j in jobs if j[2] == c])
        self.assertTrue(all(info[a]["pair_id"] == info[b]["pair_id"] for a, b in zip(order[::2], order[1::2])))
        first = Counter(j[1] for i, j in enumerate(jobs) if i == 0 or jobs[i - 1][2] != j[2])
        self.assertGreater(min(first["shallow"], first["deep"]), 30)
        self.assertGreater(sum(a != b for a, b in zip([j[0] for j in jobs], [j[0] for j in jobs][1:])), 10)
        extra = [j for j in jobs if j[1] == rn.EXTRA_ARM]
        self.assertTrue(all(j[0] == "S" and info[j[2]]["role"] == "active" for j in extra))
        with self.assertRaisesRegex(ValueError, "Incomplete"):
            rn.build_schedule(cases[1:], "formal")

    def test_live_runs_are_gated(self) -> None:
        with mock.patch.object(rn, "evaluate_attempt", side_effect=AssertionError("gate let a run start")):
            for mode in ("pilot", "formal"):
                with self.assertRaisesRegex(SystemExit, "REFUSED"):
                    rn.main(["--mode", mode, "--profiles", "qwen4"])


REAL_VISIBLE_FILES = rn.visible_files


class CutOff(BaseException):
    """Ends an attempt without giving the runner a chance to write anything."""


class TestLiveRuns(unittest.TestCase):
    """`run_profile` with the frozen kernel and a scripted server in place of the model."""

    URL = "http://127.0.0.1:18000/v1/chat/completions"
    SANDBOX = {"mode": "podman", "image": "img", "image_id": "sha256:aa"}

    def setUp(self) -> None:
        self._td = tempfile.TemporaryDirectory()
        self.addCleanup(self._td.cleanup)
        base = Path(self._td.name)
        self.inst, self.out = base / "inst", base / "runs"
        cases = gen.planned_cases("pilot")
        for c in cases:
            (self.inst / c["case"] / "input/data").mkdir(parents=True)
            (self.inst / c["case"] / "input/prompt.md").write_text(f"case={c['case']}")
        write_pool(self.inst, "pilot", cases)
        self.cases = [c["case"] for c in cases]
        # case -> its next replies, 200 once used up: HTTP status, or (status, seconds until the reply);
        # "long" is HTTP 400 for a too long context, "cut" kills the attempt like a loss of power
        self.status: dict[str, list] = {}
        self.now = 0.0
        self.requests: Counter[str] = Counter()
        clean = {**rn.collect_provenance(), "git_dirty": False, "git_dirty_files": []}
        real_client = httpx.Client
        for patch in (
            mock.patch.object(rn, "collect_provenance", return_value=clean),
            mock.patch.object(rn, "WORK_ROOT", base / "work"),
            mock.patch.object(rn, "visible_files", self.visible),
            mock.patch.object(rn, "_monotonic", lambda: self.now),
            mock.patch.object(rn.eval_kernel, "time", SimpleNamespace(time=lambda: self.now, sleep=lambda _s: None)),
            mock.patch.object(rn.eval_kernel, "SANDBOX_MODE", "subprocess"),
            mock.patch.object(rn.eval_kernel, "run_sandboxed_bash", self.bash),
            mock.patch.object(rn.eval_kernel.httpx, "Client",
                              lambda **kw: real_client(transport=httpx.MockTransport(self.reply), **kw)),
            mock.patch("time.sleep"),
        ):
            patch.start()
            self.addCleanup(patch.stop)

    @staticmethod
    def visible(policy, data_dir: Path, *, memory_max: str) -> tuple[dict[str, str], list[str]]:
        """What the probe container reports, without a container."""
        tools = {f"tools/{n}": hashlib.sha256(c.encode()).hexdigest() for n, c in policy.workspace_tools.items()}
        return {**tools, **{f"data/{f.relative_to(data_dir)}": gate.sha256_of(f) for f in data_dir.rglob("*") if f.is_file()}}, []

    @staticmethod
    def bash(command: str, work_dir: Path, *_a, **_k) -> tuple[int, str, float]:
        (work_dir / "answer.json").write_text(command)
        return 0, "", 0.0

    def reply(self, request: httpx.Request) -> httpx.Response:
        messages = json.loads(request.content)["messages"]
        case = messages[1]["content"].removeprefix("case=")
        self.requests[case] += 1
        queue = self.status.get(case, [])
        code = queue.pop(0) if queue else 200
        if isinstance(code, tuple):
            code, seconds = code
            self.now += seconds
        if code == "cut":
            raise CutOff
        if code == "long":
            return httpx.Response(400, json={"error": {"message": "This model's maximum context length is 8 tokens."}})
        if code != 200:
            text = {400: "bad tool arguments", 404: "The model `x` does not exist.", 401: "Unauthorized", 503: "busy"}[code]
            return httpx.Response(code, json={"error": {"message": text, "code": code}})
        msg: dict = {"role": "assistant", "content": "done"}
        if len(messages) == 2:
            call = {"name": "bash", "arguments": json.dumps({"command": json.dumps({"T": 1})})}
            msg = {"role": "assistant", "content": "", "tool_calls": [{"id": "c1", "type": "function", "function": call}]}
        return httpx.Response(200, json={"choices": [{"message": msg, "finish_reason": "stop"}], "usage": {}})

    def run_pilot(self, sandbox: dict[str, str] | None = None, url: str = URL, reason: str | None = None) -> dict:
        with mock.patch.object(rn, "preflight", return_value=sandbox or self.SANDBOX), \
                contextlib.redirect_stdout(io.StringIO()):
            return rn.run_profile("pilot", self.inst, self.out, "qwen4", allow_pilot=True, workers=1,
                                  api_base_url=url, api_key="test", resume_reason=reason)

    def assert_nothing_ran(self) -> None:
        self.assertFalse(self.requests)
        self.assertEqual({p.name for p in self.out.rglob("*") if p.is_file()} - {rn.LOCK_FILE}, set())

    def log(self, name: str = "attempts") -> list[dict]:
        return rn.RunLog.read(self.out / f"qwen4/{name}.jsonl")

    def results(self, case: str) -> list[dict]:
        """Results of the two arms of a case, in the order they ran."""
        rows = [json.loads(p.read_text()) for p in self.out.glob(f"qwen4/*/*/{case}/result.json")]
        self.assertEqual(len(rows), 2)
        return sorted(rows, key=lambda r: r["started_at"])

    def test_api_errors_are_retried_and_never_cached(self) -> None:
        once, never, rejected, at_once, mixed = self.cases[:5]
        self.status = {
            once: [404], never: [404] * 6,
            rejected: [200, 400] * 6,  # every attempt: one reply, then HTTP 400
            at_once: [400] * 6,  # every attempt: HTTP 400 on the first request
            mixed: [404, *[200, 400] * 2, 200, 400, 400, 200, 400],  # first arm: one 404; second arm: one attempt without a reply
        }
        rep = self.run_pilot()
        self.assertEqual(rep["terminations"], {"final": 24, "api_error": 8})
        self.assertEqual(rep["n_to_rerun"], 6)
        # 404, then success.
        self.assertEqual(sorted(r["attempt_retries_used"] for r in self.results(once)), [0, 1])
        self.assertTrue(all(r["termination"] == "final" and rn.is_settled(r) for r in self.results(once)))
        self.assertEqual(len(list(self.out.glob(f"qwen4/*/*/{once}.transport_retry_0"))), 1)
        # Only HTTP 400 after a reply, on every attempt, is a failed run. Everything else has to be repeated.
        for case, settled, turns in ((never, False, [[0, 0, 0]] * 2), (rejected, True, [[1, 1, 1]] * 2),
                                     (at_once, False, [[0, 0, 0]] * 2), (mixed, False, [[0, 1, 1], [1, 0, 1]])):
            rows = self.results(case)
            self.assertCountEqual([[e["llm_turns"] for e in r["attempt_errors"]] for r in rows], turns)
            for r in rows:
                self.assertEqual((r["termination"], r["attempt_retries_used"]), ("api_error", 2))
                self.assertEqual(rn.is_settled(r), settled, r["attempt_errors"])
        for r in self.results(at_once):
            self.assertTrue(all(e["error"].startswith(rn.HTTP_400_ERROR) for e in r["attempt_errors"]))

        self.requests.clear()
        rep = self.run_pilot(reason="server restarted")
        self.assertEqual((rep["terminations"], rep["n_to_rerun"]), ({"final": 30, "api_error": 2}, 0))
        self.assertEqual(set(self.requests), {never, at_once, mixed})
        # The earlier attempts of the repeated runs are kept.
        self.assertEqual(len(list(self.out.glob(f"qwen4/*/*/{never}.transport_retry_*"))), 6)

    def test_context_overflow_counts_only_after_a_reply(self) -> None:
        at_once, later, recovers, mixed = self.cases[:4]
        self.status = {at_once: ["long"] * 6, later: [200, "long"] * 2, recovers: ["long"],
                       mixed: ["long", 200, 400, 200, 400] * 2}
        rep = self.run_pilot()
        self.assertEqual(rep["terminations"], {"final": 26, "context_overflow": 4, "api_error": 2})
        self.assertEqual(rep["n_to_rerun"], 4)
        for case, term, retries, turns, settled in ((at_once, "context_overflow", 2, 0, False),
                                                    (later, "context_overflow", 0, 1, True), (mixed, "api_error", 2, 1, False)):
            for r in self.results(case):
                self.assertEqual((r["termination"], r["attempt_retries_used"], r["llm_turns"]), (term, retries, turns))
                self.assertEqual(rn.is_settled(r), settled)
        self.assertEqual(sorted(r["attempt_retries_used"] for r in self.results(recovers)), [0, 1])
        for r in self.results(at_once):
            self.assertEqual([("maximum context length" in e["error"], e["llm_turns"]) for e in r["attempt_errors"]], [(True, 0)] * 3)
        self.requests.clear()
        rep = self.run_pilot(reason="server restarted")
        self.assertEqual((rep["terminations"], rep["n_to_rerun"]), ({"final": 30, "context_overflow": 2}, 0))
        self.assertEqual(set(self.requests), {at_once, mixed})

    def test_transport_errors_are_repeated_on_resume(self) -> None:
        with mock.patch.object(rn, "evaluate_attempt", side_effect=OSError("no container")):
            rep = self.run_pilot()
        self.assertEqual((rep["terminations"], rep["n_to_rerun"]), ({"transport_error": 32}, 32))
        self.assertEqual(self.results(self.cases[0])[0]["attempt_errors"],
                         [{"error": "OSError: no container", "llm_turns": 0, "launch_id": self.log("launches")[0]["launch_id"]}] * 3)
        self.assertEqual(self.run_pilot(reason="podman fixed")["terminations"], {"final": 32})

    def test_config_records_the_sandbox_and_resume_compares_it(self) -> None:
        self.run_pilot()
        cfg = json.loads((self.out / "qwen4/config.json").read_text())
        self.assertEqual((cfg["sandbox"], cfg["api_base_url"]), (self.SANDBOX, self.URL))
        # Another port of the tunnel is the same run.
        moved = self.URL.replace("18000", "18001")
        self.requests.clear()
        self.run_pilot(url=moved, reason="new tunnel")
        self.assertFalse(self.requests)
        self.assertEqual(json.loads((self.out / "qwen4/config.json").read_text())["api_base_url"], moved)
        with self.assertRaisesRegex(RuntimeError, "sandbox"):
            self.run_pilot({**self.SANDBOX, "image_id": "sha256:bb"}, reason="x")

    def test_the_clock_decides_before_the_kind_of_error(self) -> None:
        late, edge, early, silent, slow_reply = self.cases[:5]
        self.status = {
            late: [(200, 600), (404, 301)],
            edge: [(200, 400), (400, 500)],  # HTTP 400 at exactly 900 s: a timeout, not one of three rejections
            early: [(200, 400), (400, 499.5)],
            silent: [(404, 1000)],  # nothing came before the error
            slow_reply: [(200, 899), (200, 31)],
        }
        rep = self.run_pilot()
        self.assertEqual((rep["terminations"], rep["n_to_rerun"]), ({"final": 30, "api_error": 2}, 0))
        for case, elapsed in ((late, 901), (edge, 900)):
            r = next(r for r in self.results(case) if r["termination"] == "api_error")
            self.assertEqual((r["attempt_number"], r["error_elapsed_s"], r["interface_error_after_limit"]), (1, elapsed, True))
            self.assertTrue(rn.is_settled(r))
            self.assertFalse(an.strict_pass({**r, "pass": True}))
        for case in (early, silent):
            self.assertEqual(sorted((r["attempt_number"], r["termination"]) for r in self.results(case)), [(1, "final"), (2, "final")])
        r = max(self.results(slow_reply), key=lambda r: r["last_reply_s"])
        self.assertEqual((r["termination"], r["last_reply_s"], r["attempt_number"]), ("final", 930.0, 1))

    def test_three_rejections_in_a_row_within_one_launch(self) -> None:
        mixed, first, resumed, again = self.cases[:4]
        reject = [200, 400]
        self.status = {
            mixed: [*reject, 200, 503, 503, 503, *reject],  # another error in between
            first: [400, *reject, *reject],  # one rejection before the first reply
            resumed: [*reject, *reject, 200, "cut"],
            again: [*reject, *reject, 200, "cut"],
        }
        with self.assertRaises(CutOff):
            self.run_pilot()
        kinds = {}
        for case in (mixed, first):
            r = max(self.results(case), key=lambda r: r["attempt_number"])
            self.assertEqual((r["attempt_number"], rn.is_settled(r)), (3, False))
            kinds[case] = [e["error"][:8] for e in r["attempt_errors"]]
        self.assertEqual(kinds, {mixed: ["HTTP 400", "LLM tran", "HTTP 400"], first: ["HTTP 400"] * 3})
        # The rejections of the first launch do not count in the second one.
        self.status = {resumed: list(reject), again: reject * 3}
        rep = self.run_pilot(reason="power cut")
        self.assertEqual((rep["terminations"], rep["n_to_rerun"], rep["n_blocked"]), ({"final": 31, "api_error": 1}, 0, 0))
        r = max(self.results(resumed), key=lambda r: r["attempt_number"])
        self.assertEqual((r["termination"], r["attempt_number"], len(r["attempt_errors"])), ("final", 5, 1))
        r = max(self.results(again), key=lambda r: r["attempt_number"])
        self.assertEqual((r["termination"], r["attempt_number"], rn.is_settled(r)), ("api_error", 6, True))
        # A failed run is never repeated.
        self.requests.clear()
        self.run_pilot(reason="nothing left to do")
        self.assertFalse(self.requests)

    def test_a_cut_off_attempt_counts_and_is_repeated(self) -> None:
        case = self.cases[0]
        self.status = {case: [200, "cut"]}
        with self.assertRaises(CutOff):
            self.run_pilot()
        rows = [r for r in self.log() if r["run"].endswith(case)]
        starts, ends = ([r for r in rows if r["event"] == e] for e in ("start", "end"))
        self.assertEqual((len(starts), len(ends)), (2, 1))
        self.assertTrue(all({"run", "attempt_number", "launch_id", "started_at"} <= r.keys() for r in starts))
        # Even a finished result file does not count without the end line; a torn line is ignored.
        log = self.out / "qwen4/attempts.jsonl"
        run = next(r["run"] for r in starts if r["run"] not in {e["run"] for e in ends})
        (self.out / "qwen4" / run / "result.json").write_text(json.dumps({"termination": "final", "llm_turns": 3}))
        with log.open("a") as fh:
            fh.write('{"event": "end", "run": "' + run)
        self.requests.clear()
        self.run_pilot(reason="power cut")
        self.assertEqual(set(self.requests), {case})
        self.assertEqual(json.loads((self.out / "qwen4" / run / "result.json").read_text())["attempt_number"], 2)
        self.assertEqual([r["attempt_number"] for r in self.log() if r["run"] == run and r["event"] == "start"], [1, 2])

    def test_stops_after_nine_attempts(self) -> None:
        plain, cut = self.cases[:2]
        self.status = {plain: [404] * 9, cut: [404] * 8 + ["cut"]}
        # One arm per case, so that the other one does not use up the replies.
        jobs = [("S", "shallow", c) for c in self.cases[:3]]
        with mock.patch.object(rn, "build_schedule", return_value=jobs), mock.patch.object(rn, "assert_job_count"):
            for launch in (1, 2):
                rep = self.run_pilot(reason="again")
                self.assertEqual((rep["n_to_rerun"], rep["n_blocked"]), (2, 0))
            with self.assertRaises(CutOff):
                self.run_pilot(reason="again")
            self.requests.clear()
            rep = self.run_pilot(reason="again")
            self.assertFalse(self.requests)
            self.assertEqual((rep["n_to_rerun"], rep["blocked"]), (0, sorted(f"S/shallow/{c}" for c in (plain, cut))))
            self.assertEqual(rep["terminations"], {"final": 1, "api_error": 1, "cut_off": 1})
            self.assertFalse(rn.is_settled(json.loads((self.out / f"qwen4/S/shallow/{plain}/result.json").read_text())))
            with mock.patch.object(rn, "run_profile", return_value=rep), contextlib.redirect_stdout(io.StringIO()), \
                    contextlib.redirect_stderr(io.StringIO()) as err:
                self.assertEqual(rn.main(["--mode", "pilot", "--allow-pilot", "--profiles", "qwen4"]), 1)
            self.assertIn("not failed runs", err.getvalue())
        for case in (plain, cut):
            self.assertEqual([r["attempt_number"] for r in self.log() if r["event"] == "start" and r["run"].endswith(case)], list(range(1, 10)))

    def test_another_launch_needs_a_reason(self) -> None:
        self.run_pilot()
        for reason in (None, "  "):
            with self.assertRaisesRegex(SystemExit, "resume-reason"):
                self.run_pilot(reason=reason)
        self.run_pilot(reason="check")
        launches = self.log("launches")
        self.assertEqual([(r["reason"], r["attempts_before"]) for r in launches], [(None, 0), ("check", 32)])
        self.assertEqual(len({r["launch_id"] for r in launches}), 2)
        (self.out / "qwen4/attempts.jsonl").unlink()
        with self.assertRaisesRegex(SystemExit, "no record of the attempts"):
            self.run_pilot(reason="check")

    def test_attempts_side_by_side_keep_their_own_times(self) -> None:
        a, b = self.cases[:2]
        both_started, b_failed = threading.Barrier(2, timeout=20), threading.Event()

        def attempt(*, task_prompt: str, attempt_dir: Path, **_k) -> dict:
            attempt_dir.mkdir(parents=True)
            (attempt_dir / "log.jsonl").write_text('{"error": "HTTP 404"}\n')
            slow = task_prompt == f"case={a}"
            both_started.wait()

            def request() -> tuple[dict, float]:
                if slow:
                    self.assertTrue(b_failed.wait(20))
                    self.now = 930.0
                    return {"choices": [{"message": {"role": "assistant"}}]}, 1.0
                self.now = 300.0
                raise RuntimeError("API error: gone")

            self.answer[threading.get_ident()] = request
            try:
                rn.eval_kernel.call_llm_httpx()
            except RuntimeError:
                b_failed.set()
                return {"termination": "api_error", "llm_turns": 1}
            return {"termination": "final", "llm_turns": 1}

        self.answer: dict = {}
        with mock.patch.object(rn, "build_schedule", return_value=[("S", "shallow", a), ("S", "deep", b)]), \
                mock.patch.object(rn, "assert_job_count"), mock.patch.object(rn, "PINNED_MAX_TRANSPORT_RETRIES", 0), \
                mock.patch.object(rn.eval_kernel, "call_llm_httpx", lambda: self.answer[threading.get_ident()]()), \
                mock.patch.object(rn, "evaluate_attempt", attempt), mock.patch.object(rn, "preflight", return_value=self.SANDBOX), \
                contextlib.redirect_stdout(io.StringIO()):
            rn.run_profile("pilot", self.inst, self.out, "qwen4", allow_pilot=True, workers=2, api_base_url=self.URL, api_key="t")
        got = {c: json.loads(next(self.out.glob(f"qwen4/*/*/{c}/result.json")).read_text()) for c in (a, b)}
        self.assertEqual((got[a]["last_reply_s"], got[a].get("error_elapsed_s")), (930.0, None))
        self.assertEqual((got[b]["last_reply_s"], got[b]["error_elapsed_s"], got[b]["interface_error_after_limit"]), (None, 300.0, False))
        self.assertEqual((got[a]["attempt_errors"], len(got[b]["attempt_errors"])), ([], 1))

    def test_changed_tools_are_recorded_and_nothing_else(self) -> None:
        test = self

        class Box:
            def __init__(self, *, work_dir: Path, ro_tools_dir: Path, **_k) -> None:
                self.work_dir, self.ro_tools_dir, self._started = work_dir, ro_tools_dir, False

            def start(self) -> None:
                self._started = True

            def exec_bash(self, command: str, *, timeout_s: int) -> tuple[int, str, float]:
                if test.edit:
                    tool = next(p.name for p in self.ro_tools_dir.iterdir() if p.name in rn.TOOL_NAMES.values())
                    (self.work_dir / tool).write_text("print('mine')")
                return test.bash(command, self.work_dir)

            def stop(self) -> None:
                self._started = False

        with mock.patch.object(rn.eval_kernel, "SANDBOX_MODE", "podman"), mock.patch.object(rn.sandbox_podman, "OCITaskSandbox", Box):
            for self.edit in (False, True):
                self.out = self.out.parent / f"runs_{self.edit}"
                self.assertEqual(self.run_pilot()["terminations"], {"final": 32})
                for case in self.cases:
                    tool = rn.TOOL_NAMES["N" if "_n_" in case else "S"]
                    for r in self.results(case):
                        self.assertEqual(r["workspace_tools"]["changed"], [tool] if self.edit else [])
                        self.assertTrue({f"tools/{tool}", "tools/inspect_geo.py"} <= r["workspace_tools"]["sha256"].keys())
                        self.assertTrue(rn.is_settled(r))
            self.assertIs(rn.sandbox_podman.OCITaskSandbox, Box)  # the wrapper is gone again

    def test_refuses_a_workspace_with_the_wrong_tool(self) -> None:
        deep = hashlib.sha256(rn.tool_source("deep", "S").encode()).hexdigest()

        def planted(change: dict[str, str], elsewhere: list[str]):
            return lambda p, d, **k: ({**self.visible(p, d, **k)[0], **change}, elsewhere) if p.name == "shallow" else self.visible(p, d, **k)

        for change, elsewhere in (({"tools/gtfs_service.py": deep}, []), ({"tools/gtfs_service.py": "0" * 64}, []),
                                  ({"copy/of/tool.py": deep}, []), ({"tools/extra.py": "0" * 64}, []), ({}, ["/opt/gtfs_service.py"])):
            with mock.patch.object(rn, "visible_files", planted(change, elsewhere)), self.assertRaisesRegex(SystemExit, "S/shallow"):
                self.run_pilot()
        (self.inst / self.cases[-1] / "input/data/notes.txt").write_text(rn.tool_source("deep", "S"))
        with self.assertRaisesRegex(SystemExit, f"{self.cases[-1]}: input/data/notes.txt is new"):
            self.run_pilot()
        write_pool(self.inst, "pilot", gen.planned_cases("pilot"))  # as if the generator had put it there
        with self.assertRaisesRegex(SystemExit, f"{self.cases[-1]}: input holds a tool"):
            self.run_pilot()
        self.assert_nothing_ran()

    def test_every_launch_compares_the_input_files_and_leaves_hidden_alone(self) -> None:
        case = self.inst / self.cases[3]
        (case / "hidden").mkdir()
        (case / "hidden/truth.json").write_text("{}")
        write_pool(self.inst, "pilot", gen.planned_cases("pilot"))
        real_open, real_bytes = Path.open, Path.read_bytes

        def guarded(real):
            def call(path: Path, *a, **k):
                assert "hidden" not in path.parts, path
                return real(path, *a, **k)
            return call

        def refused(why: str, reason: str | None = None) -> None:
            with self.assertRaisesRegex(SystemExit, f"not those of manifest.json:\n{self.cases[3]}: {why}$"):
                self.run_pilot(reason=reason)

        wrong = (("prompt", "input/prompt.md is changed"), ("added", "input/data/new.txt is new"), ("removed", "input/prompt.md is missing"))
        with mock.patch.object(Path, "open", guarded(real_open)), mock.patch.object(Path, "read_bytes", guarded(real_bytes)):
            for change, why in wrong:
                with changed_item(case, change):
                    refused(why)
            self.assertFalse(self.out.exists())
            self.assertEqual(self.run_pilot()["terminations"], {"final": 32})
            self.requests.clear()
            for change, why in wrong:
                with changed_item(case, change):
                    refused(why, reason="again")
        self.assertFalse(self.requests)
        # A changed `hidden/` is not the business of the runner; the analysis refuses it.
        with changed_item(case, "truth"):
            self.run_pilot(reason="again")

    def test_one_model_cannot_be_started_twice(self) -> None:
        with rn.only_runner(self.out / "qwen4"):
            with self.assertRaisesRegex(SystemExit, "REFUSED: no lock on .*qwen4"):
                self.run_pilot()
            self.assert_nothing_ran()
            with rn.only_runner(self.out / "gemma4"):  # the other model has its own lock
                pass
        self.assertEqual(self.run_pilot()["terminations"], {"final": 32})
        # While a runner works, a second one is refused. A runner that dies gives the lock back.
        seen: list[str] = []

        def second(_request) -> httpx.Response:
            if not seen:
                with self.assertRaises(SystemExit) as cm:
                    self.run_pilot(reason="by mistake")
                seen.append(str(cm.exception))
            raise CutOff

        self.out = self.out.parent / "runs2"
        with mock.patch.object(self, "reply", second), self.assertRaises(CutOff):
            self.run_pilot()
        self.assertIn("no lock on", seen[0])
        self.assertEqual(len(self.log("launches")), 1)
        self.assertEqual(self.run_pilot(reason="power cut")["terminations"], {"final": 32})

    def test_a_result_is_on_disk_before_its_end_line(self) -> None:
        steps: list[tuple[str, str]] = []
        real_sync, real_end = rn._sync, rn.RunLog.end

        def sync(path: Path) -> None:
            self.assertTrue(path.exists())
            steps.append(("sync", str(path.relative_to(self.out))))
            real_sync(path)

        def end(log, run: str, *a, **k) -> None:
            steps.append(("end", run))
            real_end(log, run, *a, **k)

        with mock.patch.object(rn, "_sync", sync), mock.patch.object(rn.RunLog, "end", end):
            self.run_pilot()
        ends = [i for i, (kind, _) in enumerate(steps) if kind == "end"]
        self.assertEqual(len(ends), 32)
        for i in ends:
            run = f"qwen4/{steps[i][1]}"
            up = [run, *(str(p) for p in Path(run).parents[:3])]
            self.assertEqual(steps[i - 5:i], [("sync", f"{run}/result.json"), *(("sync", p) for p in up)])

    def test_probe_container_is_mounted_like_a_run(self) -> None:
        data = Path(self._td.name) / "data"
        data.mkdir()
        (data / "a.csv").write_text("1")
        policy, made, answer = rn.make_policy("deep", "S"), [], {"rc": 0, "extra": ""}

        class Fake:
            """Reports the files of its mounts, as the script inside the container does."""

            def __init__(self, **kw) -> None:
                self.kw = kw
                made.append({**kw, "tools": sorted(p.name for p in kw["ro_tools_dir"].iterdir())})

            def __enter__(self):
                return self

            def __exit__(self, *_a) -> None:
                made[-1]["closed"] = True

            def exec_bash(self, command: str, *, timeout_s: int) -> tuple[int, str, float]:
                made[-1]["command"] = command
                files = {f"{n}/{p.name}": gate.sha256_of(p) for n, d in (("tools", self.kw["ro_tools_dir"]), ("data", self.kw["input_data_dir"]))
                         for p in d.iterdir()}
                return answer["rc"], answer["extra"] or f"noise\nPROBE {json.dumps([files, ['/opt/x.py']])}\n", 0.0

        # Not the stand-in of this class: the real function with a made-up container.
        with mock.patch.object(rn, "visible_files", REAL_VISIBLE_FILES), mock.patch.object(rn.sandbox_podman, "OCITaskSandbox", Fake):
            files, elsewhere = rn.visible_files(policy, data, memory_max="3G")
            for change in ({"rc": 1}, {"rc": 0, "extra": "no line"}):
                answer.update(change)
                with self.assertRaisesRegex(SystemExit, "probe container failed"):
                    rn.visible_files(policy, data, memory_max="3G")
        self.assertEqual(files, {"tools/gtfs_service.py": gate.sha256_of(REPO_ROOT / "tools_rq2/deep/gtfs_service.py"), "data/a.csv": gate.sha256_of(data / "a.csv"),
                                 "tools/inspect_geo.py": hashlib.sha256(rn.RQ2_INSPECT_GEO_PY.encode()).hexdigest()})
        self.assertEqual(elsewhere, ["/opt/x.py"])
        box = made[0]
        self.assertEqual((box["image"], box["input_data_dir"], box["memory_max"], box["closed"]), (rn.eval_kernel.OCI_IMAGE, data, "3G", True))
        self.assertEqual(box["tools"], ["gtfs_service.py", "inspect_geo.py"])
        for name in rn.TOOL_NAMES.values():  # the deep tools are searched for by their digests
            self.assertIn(gate.sha256_of(REPO_ROOT / "tools_rq2" / name), box["command"])
        self.assertIn(gate.sha256_of(rn.TOOLS["S", "deep"]), box["command"])

    def test_formal_runs_need_both_receipts_of_this_pool(self) -> None:
        cases = gen.planned_cases("formal")
        for c in cases:
            (self.inst / c["case"] / "input/data").mkdir(parents=True, exist_ok=True)
            (self.inst / c["case"] / "input/prompt.md").write_text(f"case={c['case']}")
        man = self.inst / "manifest.json"
        write_pool(self.inst, "formal", cases)
        release = {"id": 7, "url": "u", "published_at": "2027-01-01T00:00:00Z", "freeze_manifest_sha256": "0" * 64, "commit": "c"}
        frozen = {"sandbox_image": {"id": self.SANDBOX["image_id"]}, "schedule_seed": rn.DEFAULT_SCHEDULE_SEED,
                  "models": rn.CONFIRMATORY_PROFILES}

        def run(profile: str = "qwen4", now_frozen: dict = frozen, **kw) -> dict:
            with mock.patch.object(rn, "check_release", return_value=(now_frozen, release)), \
                    mock.patch.object(rn, "preflight", return_value=self.SANDBOX), contextlib.redirect_stdout(io.StringIO()):
                return rn.run_profile("formal", self.inst, self.out, profile, allow_formal=True, workers=4,
                                      api_base_url=self.URL, api_key="test", **kw)

        with self.assertRaisesRegex(SystemExit, "receipt of the generator"):
            run()
        gate.write_generation_receipt(self.inst, release)
        with self.assertRaisesRegex(SystemExit, "receipt of the blind check"):
            run()
        gate.write_blind_check_receipt(self.inst, {"pairs": 64})
        good = man.read_text()
        man.write_text(good + " ")  # another pool with the receipts of the old one
        with self.assertRaisesRegex(SystemExit, "belongs to another pool"):
            run()
        man.write_text(good)
        for change, why in (({"schedule_seed": 1}, "schedule seed"), ({"sandbox_image": {}}, "sandbox image"), ({"models": {}}, "settings of qwen4")):
            with self.assertRaisesRegex(SystemExit, why):
                run(now_frozen={**frozen, **change})
        # The receipts still fit the manifest, but one item is no longer the one that was checked.
        for change in ("prompt", "added", "removed"):
            with changed_item(self.inst / cases[7]["case"], change), self.assertRaisesRegex(SystemExit, f"\n{cases[7]['case']}: input/"):
                run()
        self.assert_nothing_ran()
        self.assertEqual(run()["terminations"], {"final": 288})
        cfg = json.loads((self.out / "qwen4/config.json").read_text())
        self.assertEqual(cfg["release"], release)
        self.assertEqual({cfg[k]["pool_manifest_sha256"] for k in ("generation_receipt", "blind_check_receipt")}, {gate.sha256_of(man)})
        # A receipt written again is another one: the runs belong to the first.
        gate.write_blind_check_receipt(self.inst, {"pairs": 63})
        with self.assertRaisesRegex(RuntimeError, "blind_check_receipt"):
            run(resume_reason="x")

    def test_nothing_starts_when_the_preflight_refuses(self) -> None:
        with mock.patch.object(rn, "preflight", side_effect=SystemExit("REFUSED: x")):
            with self.assertRaisesRegex(SystemExit, "REFUSED"):
                rn.run_profile("pilot", self.inst, self.out, "qwen4", allow_pilot=True, api_base_url=self.URL)
        self.assert_nothing_ran()


class TestPreflight(unittest.TestCase):
    def check(self, *, mode: str = "podman", podman: str | None = "/bin/podman", image_rc: int = 0,
              reply: object = None, url: str = TestLiveRuns.URL, key: str | None = "secret-key") -> dict[str, str]:
        reply = reply or httpx.Response(200, json={"data": [{"id": "qwen4-35b-a3b"}]})
        inspect = subprocess.CompletedProcess([], image_rc, "sha256:aa\n" if image_rc == 0 else "", "")
        get = mock.Mock(side_effect=[reply])
        with mock.patch.object(rn.eval_kernel, "SANDBOX_MODE", mode), mock.patch.object(rn.eval_kernel, "OCI_IMAGE", "img"), \
                mock.patch.object(rn.shutil, "which", return_value=podman), \
                mock.patch.object(rn.subprocess, "run", return_value=inspect), mock.patch.object(rn.httpx, "get", get):
            out = rn.preflight("qwen4-35b-a3b", api_base_url=url, api_key=key)
        self.assertEqual(get.call_args.args, ("http://127.0.0.1:18000/v1/models",))
        self.assertEqual(get.call_args.kwargs["headers"], {"Authorization": "Bearer secret-key"})
        return out

    def test_accepts_podman_and_the_served_model(self) -> None:
        self.assertEqual(self.check(), {"mode": "podman", "image": "img", "image_id": "sha256:aa"})

    def test_refusals(self) -> None:
        for change, why in [
            ({"mode": "auto"}, "GEO_RSI_SANDBOX_MODE=podman"),
            ({"mode": "subprocess"}, "GEO_RSI_SANDBOX_MODE=podman"),
            ({"podman": None}, "not on PATH"),
            ({"image_rc": 1}, "image"),
            ({"url": "http://127.0.0.1:18000/v1"}, "chat/completions"),
            ({"reply": httpx.Response(401, json={"error": "Unauthorized"})}, "HTTP 401"),
            ({"reply": httpx.ConnectError("refused")}, "ConnectError"),
            ({"reply": httpx.Response(200, text="<html>")}, "could not be read"),
            ({"reply": httpx.Response(200, json={"data": [{"id": "gemma4-26b-a4b-fp8"}]})}, "offers"),
        ]:
            with self.assertRaisesRegex(SystemExit, why) as cm:
                self.check(**change)
            self.assertIn("REFUSED", str(cm.exception))
            self.assertNotIn("secret-key", str(cm.exception))

    def test_only_local_addresses(self) -> None:
        path = "/v1/chat/completions"
        for host in ("127.0.0.1:18000", "127.0.0.1", "localhost:8000", "LOCALHOST"):
            self.assertTrue(rn.is_local_url(f"http://{host}{path}"), host)
        for url in ("https://dashscope.aliyuncs.com/compatible-mode" + path, f"http://127.0.0.1.example.org{path}",
                    f"http://localhost.example.org{path}", f"http://example.org/127.0.0.1{path}",
                    f"http://127.0.0.1@example.org{path}", f"http://example.org{path}?h=localhost",
                    f"127.0.0.1:18000{path}", f"http://[{path}", ""):
            self.assertFalse(rn.is_local_url(url), url)
            with mock.patch.object(rn.eval_kernel, "load_api_key", side_effect=AssertionError("key read")), \
                    self.assertRaisesRegex(SystemExit, "API host"):
                self.check(url=url, key=None)

    def test_no_command_line_bypass(self) -> None:
        options = {o for a in rn.build_arg_parser()._actions for o in a.option_strings}
        words = ("podman", "sandbox", "preflight", "skip", "remote", "local", "host")
        self.assertFalse([o for o in options if any(w in o for w in words)])


if __name__ == "__main__":
    unittest.main(verbosity=1)

#!/usr/bin/env python3
"""Unit tests of the tool-depth study (stdlib unittest; GIS python; no model calls, no formal seeds)."""

from __future__ import annotations

import contextlib
import copy
import hashlib
import io
import json
import subprocess
import sys
import tempfile
import unittest
import warnings
from collections import Counter
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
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


# ---------------------------------------------------------------------------
# Synthetic records: k_* = passes among 32 pairs, same for both models
# ---------------------------------------------------------------------------
def make_records(rates: dict[tuple[str, str, str], int], *, clear: int = 20) -> list[dict]:
    """`rates[(family, role, arm)]` passing pairs of 32; pass sets are staggered so SE > 0."""
    out = []
    for fam in an.FAMILIES:
        for i in range(32):
            for role in ("active", "twin"):
                for arm in rn.arms_for(fam, role, "formal"):
                    k = clear if arm == an.EXTRA_ARM else rates[(fam, role, arm)]
                    for m_i, m in enumerate(an.MODELS):
                        ok = (i * 7 + 5 * m_i + (3 if role == "twin" else 0)) % 32 < k
                        out.append({
                            "profile": m, "family": fam, "arm": arm, "role": role, "pair_id": f"{fam}{i + 1:03d}",
                            "case": f"{fam}{i}{role}", "city": "vienna", "dst_kind": ("spring", "fallback")[i % 2] if fam == "S" else None,
                            "termination": "final", "pass": ok, "completion_tokens": 1000 if arm == "deep" else 2000,
                            "tool_called": True, "tool_completed": True, "failure_subtype": None,
                        })
    return out


def rates(n: tuple[int, int, int, int], s: tuple[int, int, int, int]) -> dict[tuple[str, str, str], int]:
    """Per family: active shallow, active deep, twin shallow, twin deep."""
    cells = (("active", "shallow"), ("active", "deep"), ("twin", "shallow"), ("twin", "deep"))
    return {(f, r, a): k for f, ks in (("N", n), ("S", s)) for (r, a), k in zip(cells, ks)}


def pairs_from(act_n, twin_n, act_s, twin_s) -> dict[str, list[dict]]:
    def fam(name, act, twin):
        return [{"pair_id": f"{name}{i}", "city": None, "dst_kind": None, "act": a, "twin": t, "did": a - t}
                for i, (a, t) in enumerate(zip(act, twin))]
    return {"N": fam("N", act_n, twin_n), "S": fam("S", act_s, twin_s)}


def spread(total_halves: int, n: int = 32) -> list[float]:
    """n values in {0, 0.5, 1} that sum to total_halves / 2."""
    v = [0.0] * n
    for i in range(total_halves):
        v[(i * 5) % n] += 0.5
    return v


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


class TestGenerator(unittest.TestCase):
    def test_seed_plan(self) -> None:
        gen.register_runtime_bands()
        formal, pilot = gen.MODE_SPECS["formal"], gen.MODE_SPECS["pilot"]
        self.assertEqual((formal["n_seeds"][0], formal["n_seeds"][-1], len(formal["n_seeds"])), (7840, 7871, 32))
        self.assertEqual((formal["s_seeds"][0], formal["s_seeds"][-1], len(formal["s_seeds"])), (7872, 7903, 32))
        self.assertEqual((formal["backups"][0], formal["backups"][-1]), (7904, 7999))
        used = [s for m in (pilot, formal) for k in ("n_seeds", "s_seeds", "backups") for s in m[k]]
        # 7820..7828 belong to the first pilot. The repeated pilot has transit items only.
        self.assertEqual(sorted(used), list(range(7829, 8000)))
        self.assertEqual((pilot["n_seeds"], pilot["s_seeds"], pilot["s_ch_occ"]), ([], [7829, 7830, 7831, 7832], [1, 0, 1, 1]))
        self.assertEqual(pilot["backups"], list(range(7833, 7840)))
        from benchmarks import gen_rq2_rns as g

        got = [g._discover_dst_dates(g.CITY_TZ[c], *gen.YEAR_KEYS["v3_depth_pilot"])[o] for c, o in zip(gen.CITIES, pilot["s_ch_occ"])]
        self.assertEqual(got, [("20331030", "fallback"), ("20330327", "spring"), ("20331030", "fallback"), ("20331002", "spring")])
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

    def test_formal_gate_checks_tag_digests_and_tree(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            repo = Path(td)
            git = ["git", "-C", td, "-c", "user.name=t", "-c", "user.email=t@example.org", "-c", "commit.gpgsign=false"]

            def commit() -> None:
                subprocess.run([*git, "add", "-A"], check=True, capture_output=True)
                subprocess.run([*git, "commit", "-qm", "x"], check=True, capture_output=True)

            subprocess.run(["git", "init", "-q", td], check=True)
            for rel in gen.FROZEN_PATHS:
                (repo / rel).parent.mkdir(parents=True, exist_ok=True)
                (repo / rel).write_text(rel)
            rows = "".join(f"| `{r}` | x | `{gen.hashlib.sha256(r.encode()).hexdigest()}` |\n" for r in gen.FROZEN_PATHS)
            (repo / gen.PREREG_DOC).parent.mkdir(parents=True, exist_ok=True)
            (repo / gen.PREREG_DOC).write_text(rows)
            commit()
            with self.assertRaisesRegex(SystemExit, "does not exist"):
                gen.assert_v3_depth_prereg_ready(True, repo_root=repo)
            subprocess.run([*git, "tag", gen.TAG_NAME], check=True)
            gen.assert_v3_depth_prereg_ready(True, repo_root=repo)
            with self.assertRaisesRegex(SystemExit, "allow-formal"):
                gen.assert_v3_depth_prereg_ready(False, repo_root=repo)
            (repo / "stray.txt").write_text("x")
            with self.assertRaisesRegex(SystemExit, "not clean"):
                gen.assert_v3_depth_prereg_ready(True, repo_root=repo)
            (repo / "stray.txt").unlink()
            (repo / gen.FROZEN_PATHS[0]).write_text("changed")
            with self.assertRaisesRegex(SystemExit, "mismatch"):
                gen.assert_v3_depth_prereg_ready(True, repo_root=repo)

    def test_every_module_of_runner_and_analysis_is_frozen(self) -> None:
        self.assertIn("analyze_rq2_confirmatory.py", gen.FROZEN_PATHS)
        code = ("import sys, run_rq2_v3_depth, analyze_rq2_v3_depth\n"
                "print('\\n'.join(str(m.__file__) for m in list(sys.modules.values()) if getattr(m, '__file__', None)))")
        out = subprocess.run([sys.executable, "-B", "-c", code], cwd=REPO_ROOT, capture_output=True, text=True, check=True).stdout
        paths = [Path(x).resolve() for x in out.splitlines()]
        used = {str(x.relative_to(REPO_ROOT)) for x in paths if x.is_relative_to(REPO_ROOT) and x.name != "__init__.py"}
        self.assertIn("run_rq2_v3_depth.py", used)
        self.assertEqual(used - set(gen.FROZEN_PATHS), set())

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
        self.assertEqual({m: d.name for m, d in gen.DEFAULT_OUT_DIRS.items()}, {"pilot": "instances_pilot_s2", "formal": "instances_formal"})
        root = self.base / "runs"
        for name in ("instances_pilot/v3d_s_001/input", "pilot/qwen4"):
            (root / name).mkdir(parents=True)
            (root / name / "keep.txt").write_text(name)

        def digest() -> dict[str, tuple[bytes, int]]:
            return {str(p.relative_to(root)): (p.read_bytes(), p.stat().st_mtime_ns) for p in sorted(root.rglob("*"))
                    if p.is_file() and "_s2" not in str(p)}

        before = digest()
        burned = {**gen.MODE_SPECS["pilot"], "seed_band": "rq2_confirmatory", "s_seeds": [7260, 7261, 7262, 7263],
                  "backups": [7264], "year_key": "v3_depth_offline", "burned_suites": ("rq2_rns_confirmatory_7000",)}
        out = {"pilot": root / "instances_pilot_s2"}
        with mock.patch.dict(gen.MODE_SPECS, pilot=burned), mock.patch.dict(gen.DEFAULT_OUT_DIRS, out), \
                mock.patch.object(gen, "city_osm_sha256", return_value={}), contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(gen.main(["--mode", "pilot", "--allow-pilot", "--workers", "4"]), 0)
            with self.assertRaisesRegex(FileExistsError, "not empty"):
                gen.generate("pilot", root / "instances_pilot", allow_pilot=True)
        self.assertEqual(digest(), before)
        manifest = json.loads((root / "instances_pilot_s2/manifest.json").read_text())
        self.assertEqual((manifest["n_pairs"], Counter(p["dst_kind"] for p in manifest["pairs"])), (4, {"spring": 2, "fallback": 2}))
        self.assertEqual({m["rq2_family"] for m in manifest["instances"]}, {"S"})
        self.assertEqual(rn.RUN_NAMES["pilot"], "pilot_s2")


class TestRunner(unittest.TestCase):
    def test_dry_run_counts(self) -> None:
        want = {"formal": (288, {"N": 128, "S": 128}, 32, 576), "pilot": (16, {"N": 0, "S": 16}, 0, 32)}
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
        (self.inst / "manifest.json").write_text(json.dumps({"mode": "v3_depth_pilot", "instances": cases}))
        self.cases = [c["case"] for c in cases]
        # case -> HTTP status of its next requests, 200 once used up; "long" is HTTP 400 for a too long context
        self.status: dict[str, list[int | str]] = {}
        self.requests: Counter[str] = Counter()
        clean = {**rn.collect_provenance(), "git_dirty": False, "git_dirty_files": []}
        real_client = httpx.Client
        for patch in (
            mock.patch.object(rn, "collect_provenance", return_value=clean),
            mock.patch.object(rn, "WORK_ROOT", base / "work"),
            mock.patch.object(rn.eval_kernel, "SANDBOX_MODE", "subprocess"),
            mock.patch.object(rn.eval_kernel, "run_sandboxed_bash", self.bash),
            mock.patch.object(rn.eval_kernel.httpx, "Client",
                              lambda **kw: real_client(transport=httpx.MockTransport(self.reply), **kw)),
            mock.patch("time.sleep"),
        ):
            patch.start()
            self.addCleanup(patch.stop)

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
        if code == "long":
            return httpx.Response(400, json={"error": {"message": "This model's maximum context length is 8 tokens."}})
        if code != 200:
            text = {400: "bad tool arguments", 404: "The model `x` does not exist.", 401: "Unauthorized"}[code]
            return httpx.Response(code, json={"error": {"message": text, "code": code}})
        msg: dict = {"role": "assistant", "content": "done"}
        if len(messages) == 2:
            call = {"name": "bash", "arguments": json.dumps({"command": json.dumps({"T": 1})})}
            msg = {"role": "assistant", "content": "", "tool_calls": [{"id": "c1", "type": "function", "function": call}]}
        return httpx.Response(200, json={"choices": [{"message": msg, "finish_reason": "stop"}], "usage": {}})

    def run_pilot(self, sandbox: dict[str, str] | None = None, url: str = URL) -> dict:
        with mock.patch.object(rn, "preflight", return_value=sandbox or self.SANDBOX), \
                contextlib.redirect_stdout(io.StringIO()):
            return rn.run_profile("pilot", self.inst, self.out, "qwen4", allow_pilot=True, workers=1,
                                  api_base_url=url, api_key="test")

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
        self.assertEqual(rep["terminations"], {"final": 8, "api_error": 8})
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
        rep = self.run_pilot()
        self.assertEqual((rep["terminations"], rep["n_to_rerun"]), ({"final": 14, "api_error": 2}, 0))
        self.assertEqual(set(self.requests), {never, at_once, mixed})
        # The earlier attempts of the repeated runs are kept.
        self.assertEqual(len(list(self.out.glob(f"qwen4/*/*/{never}.transport_retry_*"))), 6)

    def test_context_overflow_counts_only_after_a_reply(self) -> None:
        at_once, later, recovers, mixed = self.cases[:4]
        self.status = {at_once: ["long"] * 6, later: [200, "long"] * 2, recovers: ["long"],
                       mixed: ["long", 200, 400, 200, 400] * 2}
        rep = self.run_pilot()
        self.assertEqual(rep["terminations"], {"final": 10, "context_overflow": 4, "api_error": 2})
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
        rep = self.run_pilot()
        self.assertEqual((rep["terminations"], rep["n_to_rerun"]), ({"final": 14, "context_overflow": 2}, 0))
        self.assertEqual(set(self.requests), {at_once, mixed})

    def test_transport_errors_are_repeated_on_resume(self) -> None:
        with mock.patch.object(rn, "evaluate_attempt", side_effect=OSError("no container")):
            rep = self.run_pilot()
        self.assertEqual((rep["terminations"], rep["n_to_rerun"]), ({"transport_error": 16}, 16))
        self.assertEqual(self.results(self.cases[0])[0]["attempt_errors"],
                         [{"error": "OSError: no container", "llm_turns": 0}] * 3)
        self.assertEqual(self.run_pilot()["terminations"], {"final": 16})

    def test_config_records_the_sandbox_and_resume_compares_it(self) -> None:
        self.run_pilot()
        cfg = json.loads((self.out / "qwen4/config.json").read_text())
        self.assertEqual((cfg["sandbox"], cfg["api_base_url"]), (self.SANDBOX, self.URL))
        # Another port of the tunnel is the same run.
        moved = self.URL.replace("18000", "18001")
        self.requests.clear()
        self.run_pilot(url=moved)
        self.assertFalse(self.requests)
        self.assertEqual(json.loads((self.out / "qwen4/config.json").read_text())["api_base_url"], moved)
        with self.assertRaisesRegex(RuntimeError, "sandbox"):
            self.run_pilot({**self.SANDBOX, "image_id": "sha256:bb"})

    def test_nothing_starts_when_the_preflight_refuses(self) -> None:
        with mock.patch.object(rn, "preflight", side_effect=SystemExit("REFUSED: x")):
            with self.assertRaisesRegex(SystemExit, "REFUSED"):
                rn.run_profile("pilot", self.inst, self.out, "qwen4", allow_pilot=True, api_base_url=self.URL)
        self.assertFalse(self.out.exists())
        self.assertFalse(self.requests)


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


class TestStatistics(unittest.TestCase):
    def test_regression_on_published_records(self) -> None:
        data = json.loads((REPO_ROOT / "results/rq2_p3_n_v2/p3_n_v2_public_records.json").read_text(encoding="utf-8"))["N"]
        want = {"h2": (24, 0.37500, 0.062045, 6.0440, 1.83e-6), "h1": (16, 0.09375, 0.050389, 1.8605, 0.0413)}
        for stratum, (n, est, se, t, p) in want.items():
            cases = [c for c, r in data["qwen4"]["a7_H"].items() if r["stratum"] == stratum]
            d = [sum(an.strict_pass(data[m]["a7_H"][c]) - an.strict_pass(data[m]["tool_F"][c]) for m in an.MODELS) / 2 for c in cases]
            r = an.one_sample_t(d)
            self.assertEqual(r["n"], n)
            self.assertAlmostEqual(r["estimate"], est, places=5)
            self.assertAlmostEqual(r["se"], se, places=6)
            self.assertAlmostEqual(r["t"], t, places=4)
            self.assertAlmostEqual(r["p_one_sided"] / p, 1, delta=0.003)

    def test_welch_against_hand_calculation(self) -> None:
        r = an.welch_two_family_test([1.0, 0.0, 1.0, 0.0], [0.5, 0.5, 0.0, 1.0])
        v_n, v_s = (1 / 3) / 4, (1 / 6) / 4
        self.assertAlmostEqual(r["estimate"], 0.5)
        self.assertAlmostEqual(r["se"], 0.5 * (v_n + v_s) ** 0.5)
        self.assertAlmostEqual(r["df"], (v_n + v_s) ** 2 / (v_n**2 / 3 + v_s**2 / 3))
        self.assertAlmostEqual((r["ci95"][0] + r["ci95"][1]) / 2, 0.5)
        neg = an.welch_two_family_test([-1.0, 0.0, -1.0, 0.0], [-0.5, -0.5, 0.0, -1.0])
        self.assertAlmostEqual(neg["p_one_sided"], 1 - r["p_one_sided"])

    def test_zero_se_is_flagged_and_never_rejects(self) -> None:
        r = an.welch_two_family_test([1.0] * 32, [1.0] * 32)
        self.assertEqual((r["flag"], r["p_one_sided"]), ("degenerate_se_zero", None))
        t = an.gated_tests(pairs_from([1.0] * 32, [0.0] * 32, [1.0] * 32, [0.0] * 32))
        self.assertEqual(t["H1"]["status"], "not_passed")
        self.assertIn("H1", t["degenerate_se_zero"])
        self.assertEqual(an.one_sample_t([0.5] * 5)["flag"], "degenerate_se_zero")

    def test_exact_sign_flip_and_bootstrap(self) -> None:
        self.assertAlmostEqual(an.exact_sign_flip_p([[1.0, 1.0, 1.0]]), 1 / 8)
        self.assertAlmostEqual(an.exact_sign_flip_p([[1.0, 1.0], [0.5, 0.5]]), 1 / 16)
        self.assertAlmostEqual(an.exact_sign_flip_p([[0.0, 0.0]]), 1.0)
        with self.assertRaises(ValueError):
            an.exact_sign_flip_p([[0.3]])
        groups = [spread(20), spread(30)]
        lo, hi = an.pair_bootstrap_ci(groups, b=500)
        self.assertEqual([lo, hi], an.pair_bootstrap_ci(groups, b=500))
        self.assertTrue(lo < (sum(groups[0]) + sum(groups[1])) / 64 < hi)


class TestDecisionScenarios(unittest.TestCase):
    """Six synthetic scenarios of the analysis plan."""

    def run_case(self, *cols) -> tuple[dict, dict]:
        t = an.gated_tests(pairs_from(*cols))
        return t, an.select_conclusion(t)

    def test_all_pass(self) -> None:
        t, c = self.run_case(spread(40), spread(4), spread(44), spread(4))
        self.assertEqual((t["H1"]["status"], t["H2"]["status"]), ("passed", "passed"))
        self.assertEqual(c["row"], "h1_h2_both_families")
        self.assertEqual(sorted(t["H3"][f]["holm_level"] for f in an.FAMILIES), [0.0125, 0.025])
        self.assertIsNone(c["small_effect_note"])

    def test_h1_passes_h2_fails(self) -> None:
        t, c = self.run_case(spread(24), list(reversed(spread(24))), spread(24), list(reversed(spread(23))))
        self.assertEqual((t["H1"]["status"], t["H2"]["status"]), ("passed", "not_passed"))
        self.assertEqual({t["H3"][f]["status"] for f in an.FAMILIES}, {"gated_not_tested"})
        self.assertEqual(c["row"], "h1_only")

    def test_h2_passes_no_family(self) -> None:
        # Each family alone: mean 5/32, just short of the first Holm level; together significant.
        act = [1.0] * 9 + [-1.0] * 2 + [0.0] * 21
        t, c = self.run_case(act, [0.0] * 32, act, [0.0] * 32)
        self.assertEqual((t["H1"]["status"], t["H2"]["status"]), ("passed", "passed"))
        self.assertTrue(all(0.0125 < t["H3"][f]["p_one_sided"] < 0.025 for f in an.FAMILIES))
        self.assertEqual({t["H3"][f]["status"] for f in an.FAMILIES}, {"not_passed"})
        self.assertEqual(c["row"], "h1_h2_no_family")

    def test_pure_workload_in_s_is_not_credited(self) -> None:
        # N: rule effect. S: active = twin = +15 points, i.e. workload only.
        work = [0.5] * 9 + [0.0] * 23 + []
        work[9] = 0.5
        shifted = work[16:] + work[:16]
        self.assertAlmostEqual(sum(work) / 32, 0.15, delta=0.01)
        t, c = self.run_case(spread(44), spread(4), work, shifted)
        self.assertEqual((t["H1"]["status"], t["H2"]["status"], t["H3"]["N"]["status"]), ("passed",) * 3)
        self.assertEqual(t["H3"]["S"]["status"], "not_passed")
        self.assertGreater(t["H3"]["S"]["p_one_sided"], 0.4)
        self.assertEqual((c["row"], c["families_passed"]), ("h1_h2_one_family", ["N"]))

    def test_one_family_only(self) -> None:
        t, c = self.run_case(spread(2), spread(2), spread(50), spread(2))
        self.assertEqual((c["row"], c["families_passed"]), ("h1_h2_one_family", ["S"]))

    def test_h1_fails(self) -> None:
        small = [0.5, -0.5] * 16
        t, c = self.run_case(small, small, small, small)
        self.assertEqual(c["row"], "h1_fail_upper_below_sesoi")
        self.assertEqual((t["H2"]["status"], t["H3"]["N"]["status"]), ("gated_not_tested",) * 2)
        wide = [1.0] * 11 + [-1.0] * 8 + [0.0] * 13
        self.assertEqual(self.run_case(wide, wide, wide, wide)[1]["row"], "h1_fail_inconclusive")

    def test_small_effect_note_and_constant(self) -> None:
        self.assertEqual(an.SESOI_PP, 15.0)
        _, c = self.run_case(spread(8), [0.0] * 32, spread(8), [0.0] * 32)
        self.assertEqual(c["row"], "h1_h2_both_families")
        self.assertEqual(c["small_effect"], ["H2", "H3_N", "H3_S"])
        self.assertIn("幅度较小", c["small_effect_note"])


class TestFormalAnalysis(unittest.TestCase):
    R = rates((8, 28, 26, 28), (6, 28, 26, 29))

    def test_full_report(self) -> None:
        recs = make_records(self.R)
        self.assertEqual(len(recs), 576)
        rep = an.analyze_records(recs)
        self.assertEqual(rep["n_pairs"], {"N": 32, "S": 32})
        self.assertAlmostEqual(rep["tests"]["H1"]["estimate"], ((28 - 8) + (28 - 6)) / 64)
        self.assertAlmostEqual(rep["tests"]["H2"]["estimate"], ((28 - 8 - 2) + (28 - 6 - 3)) / 64)
        self.assertEqual(rep["pass_rate"]["S/active/shallow_clear"], {"k": 40, "n": 64, "rate": 40 / 64})
        ex = rep["extra_arm"]
        self.assertEqual(ex["n_pairs"], 32)
        self.assertAlmostEqual(ex["contrasts"]["clear_minus_shallow"]["estimate"], 14 / 32)
        self.assertAlmostEqual(ex["contrasts"]["deep_minus_clear"]["estimate"], 8 / 32)
        self.assertAlmostEqual(ex["contrasts"]["deep_minus_clear_vs_twin"]["estimate"], 5 / 32)
        self.assertNotIn("p_one_sided", json.dumps(ex))
        self.assertAlmostEqual(rep["mechanism"]["completion_token_ratio_deep_over_shallow"]["N"]["gmr"], 0.5)
        self.assertEqual(set(rep["sensitivity"]["s_by_transition"]), {"spring", "fallback"})
        self.assertIn("H1:", an.render_text(rep))
        json.dumps(rep)

    def test_extra_arm_never_enters_a_test(self) -> None:
        a = an.analyze_records(make_records(self.R, clear=0))
        b = an.analyze_records(make_records(self.R, clear=32))
        self.assertEqual(a["tests"], b["tests"])
        self.assertNotEqual(a["extra_arm"], b["extra_arm"])
        self.assertTrue(all(r["arm"] in an.PRIMARY_ARMS for r in an.primary_records(make_records(self.R))))

    def test_strict_pass_counts_budget_failures(self) -> None:
        for term in ("max_steps", "wall_timeout", "context_overflow", "no_answer", "api_error"):
            self.assertFalse(an.strict_pass({"pass": True, "termination": term}))
        self.assertTrue(an.answer_ok({"pass": True, "termination": "max_steps"}))

    def test_refuses_incomplete_or_broken_sets(self) -> None:
        recs = make_records(self.R)
        with self.assertRaisesRegex(SystemExit, "575 of 576"):
            an.analyze_records(recs[:-1])
        broken = copy.deepcopy(recs)
        broken[0]["termination"] = "transport_error"
        with self.assertRaisesRegex(SystemExit, "transport"):
            an.analyze_records(broken)
        rejected = [{"error": an.rn.HTTP_400_ERROR + " x", "llm_turns": 2}] * 3
        for first in ({"error": "API error: not found", "llm_turns": 2}, {**rejected[0], "llm_turns": 0}):
            broken[0].update(termination="api_error", attempt_errors=[first, *rejected[1:]])
            with self.assertRaisesRegex(SystemExit, f"qwen4/N/{broken[0]['arm']}/{broken[0]['case']} \\(api_error\\)"):
                an.analyze_records(broken)
        broken[0]["attempt_errors"] = rejected
        self.assertEqual(an.analyze_records(broken)["n_records"], 576)
        self.assertFalse(an.strict_pass({**broken[0], "pass": True}))
        # A context overflow is a failed run, unless the model never replied.
        broken[0].update(termination="context_overflow", attempt_errors=[], llm_turns=4)
        self.assertEqual(an.analyze_records(broken)["n_records"], 576)
        self.assertFalse(an.strict_pass({**broken[0], "pass": True}))
        broken[0].update(attempt_errors=[{"error": "HTTP 400 context overflow: x", "llm_turns": 0}] * 3, llm_turns=0)
        with self.assertRaisesRegex(SystemExit, f"{broken[0]['case']} \\(context_overflow\\)"):
            an.analyze_records(broken)
        self.assertTrue(an.analyze_records(recs[:-1], allow_partial=True)["partial_unit_test_only"])
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            an.pair_differences([*recs, recs[0]])

    def test_text_reference_without_the_spring_loophole(self) -> None:
        ref = an.text_reference([])
        self.assertIn("漏洞", ref["caveat"])
        full, clean = ref["S"]["text_rules_earlier"], ref["S"]["text_rules_earlier_without_spring_loophole"]
        self.assertEqual(full.keys(), clean.keys())

        def total(d: dict) -> tuple[int, int]:
            return sum(v["k"] for v in d.values()), sum(v["n"] for v in d.values())

        self.assertEqual((total(full), total(clean)), ((28, 112), (3, 70)))
        self.assertNotIn("text_rules_earlier_without_spring_loophole", ref["N"])


# ---------------------------------------------------------------------------
# Trajectories
# ---------------------------------------------------------------------------
def write_attempt(adir: Path, events: list[tuple[str, int, str]], *, scripts: dict[str, str] | None = None,
                  termination: str = "final", answer: dict | None = None, **extra) -> Path:
    adir.mkdir(parents=True, exist_ok=True)
    rows = [json.dumps({"event": "tool_exec", "command": c, "exit_code": rc, "output": o}) for c, rc, o in events]
    (adir / "log.jsonl").write_text("\n".join(rows) + "\n", encoding="utf-8")
    (adir / "result.json").write_text(json.dumps({"termination": termination, "llm_turns": 3, **extra}), encoding="utf-8")
    if answer is not None:
        (adir / "answer.json").write_text(json.dumps(answer), encoding="utf-8")
    for name, src in (scripts or {}).items():
        (adir / name).write_text(src, encoding="utf-8")
    return adir


OSM_CALL = ("python3 /work/tools/osm_graph.py build /work/data/roads.osm /work/g --profile drive", 0,
            "OSM_GRAPH profile=drive crs=EPSG:4326 | nodes=5 edges=9 | restrictions=2\n")
GTFS_CALL = ("python3 /work/tools/gtfs_service.py departures /work/data/feeds/a --date 20290325 --prev-day "
             "--out /work/d.csv --stop-events /work/s.csv", 0,
             "GTFS_FEED feed=a date=20290325 (prev=0) tz=Europe/Vienna | active_services=1\n"
             "GTFS_FEED feed=a date=20290324 (prev=1) tz=Europe/Vienna | active_services=1\nDone: wrote 9 departures\n")


class TestTrajectoryReading(unittest.TestCase):
    def setUp(self) -> None:
        self._td = tempfile.TemporaryDirectory()
        self.addCleanup(self._td.cleanup)
        self.base = Path(self._td.name)

    def test_deep_output_read(self) -> None:
        run = ("python3 /work/solve.py", 0, "")
        cases = [
            ("N", "import csv\nrows = csv.DictReader(open('/work/g/turn_graph.csv'))\n", True),
            ("N", "import csv\n# turn_graph.csv ignored\nrows = csv.DictReader(open('/work/g/edges.csv'))\n", False),
            ("S", "for r in rows:\n    t = r['epoch_utc']\n", True),
            ("S", "x = df.origin_iso_utc\n", True),
            ("S", "t = r['gtfs_time']\n", False),
        ]
        for i, (fam, src, want) in enumerate(cases):
            d = write_attempt(self.base / f"a{i}", [OSM_CALL if fam == "N" else GTFS_CALL, run], scripts={"solve.py": src})
            self.assertEqual(an.deep_output_read(d, fam), want, src)
        never_run = write_attempt(self.base / "b", [OSM_CALL], scripts={"solve.py": cases[0][1]})
        self.assertFalse(an.deep_output_read(never_run, "N"))
        heredoc = "python3 - <<'EOF'\nprint(open('/work/g/turn_graph.csv').readline())\nEOF"
        self.assertTrue(an.deep_output_read(write_attempt(self.base / "c", [(heredoc, 0, "")]), "N"))

    def test_noon_subtraction_detector(self) -> None:
        noon = "noon = datetime(y, m, d, 12, tzinfo=tz)\n"
        bad = [noon + "a = noon - timedelta(hours=12)\n", noon + "a = (noon - timedelta(hours=12)).astimezone(timezone.utc)\n",
               "a = datetime.combine(D, time(12), tzinfo=tz) - dt.timedelta(seconds=43200)\n",
               # A UTC fallback for a missing time zone elsewhere in the script does not make the noon a UTC time.
               "def zone(x):\n    tz = ZoneInfo(x) if x else ZoneInfo(\"UTC\")\n    return tz\n"
               "def start(D, tz):\n    noon = datetime(D.year, D.month, D.day, 12, 0, tzinfo=tz)\n"
               "    return (noon - timedelta(hours=12)).astimezone(timezone.utc)\n",
               noon + "a = noon + timedelta(hours=-12)\n", noon + "a = noon + dt.timedelta(hours=-12) + dt.timedelta(seconds=s)\n",
               "print 'x'\na = noon + timedelta(hours=-12)\n"]
        good = [noon + "a = noon.astimezone(timezone.utc) - timedelta(hours=12)\n", noon + "a = noon.timestamp() - 43200\n",
                noon + "n = noon.astimezone(ZoneInfo('UTC'))\na = n - timedelta(hours=12)\n", "# noon - timedelta(hours=12)\nx = 1\n",
                "start = end - timedelta(hours=12)\n", noon + "a = noon.astimezone(timezone.utc) + timedelta(hours=-12)\n",
                "a = datetime(y, m, d, 12, tzinfo=ZoneInfo('UTC')) - timedelta(hours=12)\n",
                "UTC = ZoneInfo('UTC')\na = datetime(y, m, d, 12, tzinfo=UTC) - timedelta(hours=12)\n",
                noon + "a = noon + timedelta(hours=12)\n"]
        self.assertTrue(all(an.has_local_noon_minus_12h(s) for s in bad))
        self.assertFalse(any(an.has_local_noon_minus_12h(s) for s in good))

    def test_s_failure_classes(self) -> None:
        kw = {"role": "active", "termination": "final", "answer": {"H": 1}, "label": "unknown", "candidates": [],
              "code": ["ZoneInfo(tz)"], "service_date": "20290325", "dates_requested": {"20290325"},
              "local_clock": {"H": 9}, "naive_midnight": {"H": 7}}
        same = {"answer": {"H": 9}, "naive_midnight": {"H": 9}, "label": an.S_KEY_TRAP}  # both methods agree here
        pep = "noon = datetime(y, m, d, 12, tzinfo=tz)\na = noon - timedelta(hours=12)\n"
        for change, want in [
            ({}, "other"),
            ({"termination": "max_steps"}, "budget_exhausted"),
            ({"answer": None}, "budget_exhausted"),
            ({"code": [pep], "label": an.S_KEY_TRAP}, "pep495_local_sub12"),
            ({"label": an.S_KEY_TRAP}, "naive_midnight"),
            ({"answer": {"H": 9}}, "local_clock"),
            # The answer decides first where the two methods can be told apart, the code where they cannot.
            ({"answer": {"H": 9}, "code": [pep]}, "local_clock"),
            ({**same, "code": [pep]}, "pep495_local_sub12"),
            (same, "naive_midnight"),
            ({**same, "label": "ambiguous", "candidates": [an.S_KEY_TRAP]}, "naive_midnight"),
            # On a twin this code gives the right instants, so the failure has another cause.
            ({"role": "twin", "code": ["tz = ZoneInfo(x)\n" + pep], "naive_midnight": {"H": 9}}, "other"),
            ({"role": "twin", "code": [pep], "naive_midnight": {"H": 9}, "dates_requested": {"20290324"}},
             "wrong_service_date_utc"),
            ({"answer": {"H": 9}, "termination": "wall_timeout"}, "budget_exhausted"),
            ({"dates_requested": {"20290324"}}, "wrong_service_date_utc"),
            ({"code": ["datetime.strptime(t, '%H:%M:%S'); ZoneInfo(tz)"]}, "hms_or_tz_error"),
            ({"code": ["x = int(h) * 3600"]}, "hms_or_tz_error"),
        ]:
            got = an.classify_s_failure(**{**kw, **change})
            self.assertEqual(got, want, change)
            self.assertIn(got, an.S_SUBTYPES)
        self.assertEqual(an.S_SUBTYPES[:4], ("budget_exhausted", "local_clock", "pep495_local_sub12", "naive_midnight"))
        for word in ("全部起作用题", "钟面相加", "零点转 UTC", "当地正午减 12 小时", "只能看代码"):
            self.assertIn(word, an.S_SUBTYPE_NOTE)
        d = write_attempt(self.base / "s", [GTFS_CALL])
        self.assertEqual(an.requested_service_dates(d), {"20290325"})

    def test_n_failure_classes(self) -> None:
        truth = {"T1": 100.0, "T2": 200.0, "T3": 300.0, "T4": 400.0}
        norel = {"T1": 100.0, "T2": 206.0, "T3": 300.0, "T4": 330.0}  # T4 is the restricted target
        kw = {"role": "active", "termination": "final", "label": "unknown", "opened_restrictions": True,
              "parsed_osm_relations": False, "truth": truth, "variants": {an.N_KEY_TRAP: {"values": norel}}, "answer": {**truth, "T4": 350.0}}
        for change, want in [
            ({}, "attempted_turn_logic_error"),
            ({"answer": {**truth, "T1": 140.0, "T4": 350.0}}, "global_or_overblock_bug"),
            ({"answer": {**truth, "T1": None}}, "global_or_overblock_bug"),
            ({"variants": {an.N_KEY_TRAP: {"values": {**norel, "T1": 50.0}}}}, "undetermined"),
            ({"label": an.N_KEY_TRAP}, "ignored_restrictions"),
            ({"opened_restrictions": False}, "ignored_restrictions"),
            ({"opened_restrictions": False, "parsed_osm_relations": True}, "attempted_turn_logic_error"),
            ({"label": an.N_KEY_TRAP, "parsed_osm_relations": True}, "ignored_restrictions"),
            ({"termination": "wall_timeout"}, "budget_exhausted"),
            ({"role": "twin", "opened_restrictions": False}, "global_edge_dijkstra_bug"),
            ({"role": "twin", "label": an.N_KEY_TRAP}, "global_edge_dijkstra_bug"),
            ({"role": "twin", "termination": "max_steps"}, "budget_exhausted"),
            ({"role": "twin", "variants": {"valid_ignore_turn_restrictions": {"values": truth}}}, "global_edge_dijkstra_bug"),
            ({"answer": {**truth, "T9": 1.0}}, "other"),
        ]:
            got = an.classify_n_failure(**{**kw, **change})
            self.assertEqual(got, want, change)
            self.assertIn(got, an.N_SUBTYPES)

    def _pool(self, mode: str) -> tuple[Path, Path, list[dict]]:
        inst, runs = self.base / "inst", self.base / "runs"
        cases = gen.planned_cases(mode)
        instances = [{**c, "city": "vienna", "dst_kind": "spring", "service_date": "20290325"} for c in cases]
        inst.mkdir()
        (inst / "manifest.json").write_text(json.dumps({"mode": f"v3_depth_{mode}", "instances": instances, "pairs": []}))
        return inst, runs, instances

    def test_pilot_report_is_blind(self) -> None:
        inst, runs, instances = self._pool("pilot")
        for prof in an.MODELS:
            for i, c in enumerate(instances):
                for arm in rn.arms_for(c["rq2_family"], c["role"], "pilot"):
                    call = OSM_CALL if c["rq2_family"] == "N" else GTFS_CALL
                    err = [("python3 -c 'x'", 1, "Traceback (most recent call last)\n  d = r['gtfs_time']\nKeyError: 'gtfs_time'")] if i == 0 else []
                    write_attempt(runs / prof / c["rq2_family"] / arm / c["case"], [call, *err], answer={"T": 1},
                                  seconds=100.0, started_at=1000.0 + i, finished_at=1100.0 + i)
        real_read = Path.read_text

        def guarded(self: Path, *a, **k):
            assert "hidden" not in self.parts and self.name != "answer.json", self
            return real_read(self, *a, **k)

        with mock.patch.object(Path, "read_text", guarded):
            rep = an.pilot_report(inst, runs)
        self.assertEqual((rep["n_runs"], rep["n_expected"]), (32, 32))
        self.assertEqual(rep["invocation_rate"], {"deep/S": {"k": 16, "n": 16, "rate": 1.0}, "shallow/S": {"k": 16, "n": 16, "rate": 1.0}})
        self.assertEqual(rep["deep_output_read_rate"]["S"]["k"], 0)
        self.assertEqual(rep["shallow_format_errors"]["S"]["output_parse_error"], 2)
        self.assertAlmostEqual(rep["cu"]["cu_total"]["qwen4"], 107 / 3600 * an.CU_PER_HOUR)
        self.assertEqual((rep["runs_to_repeat"], rep["cu"]["idle_gaps_removed_minutes"]), ([], {"qwen4": [], "gemma4": []}))
        self.assertNotRegex(json.dumps(rep), r"pass|truth|label|correct")

    def test_pilot_cost_leaves_out_long_pauses(self) -> None:
        # Runs overlap; the pauses are 600 s (kept) and 601 s (removed), whatever the order of the list.
        spans = [(1000.0, 1300.0), (1100.0, 1200.0), (1900.0, 2000.0), (2601.0, 2700.0)]
        self.assertEqual(an.busy_seconds(spans[::-1]), (1700.0 - 601.0, [601.0]))
        self.assertEqual(an.busy_seconds(spans[:1]), (300.0, []))
        inst, runs, instances = self._pool("pilot")
        for c, start, end in zip(instances, (1.0, 5000.0), (
                {"termination": "api_error", "attempt_errors": [{"error": "API error: x", "llm_turns": 0}] * 3},
                {"termination": "final"})):
            write_attempt(runs / "qwen4" / c["rq2_family"] / "deep" / c["case"], [OSM_CALL], seconds=100.0,
                          started_at=start, finished_at=start + 100.0, **end)
        rep = an.pilot_report(inst, runs)
        self.assertAlmostEqual(rep["cu"]["wall_hours"]["qwen4"], 200 / 3600)
        self.assertEqual(rep["cu"]["idle_gaps_removed_minutes"]["qwen4"], [round(4899 / 60, 1)])
        self.assertIn("10 分钟", rep["cu"]["note"])
        self.assertEqual(rep["runs_to_repeat"], [f"qwen4/{instances[0]['rq2_family']}/deep/{instances[0]['case']} (api_error)"])

    def _write_configs(self, inst: Path, runs: Path, **change) -> None:
        sha = hashlib.sha256((inst / "manifest.json").read_bytes()).hexdigest()
        for m in an.MODELS:
            cfg = {"mode": "v3_depth_formal_unscored", "profile": m, "instances_manifest_file_sha256": sha, "n_jobs": 288,
                   "model_override": None, "api_base_url": TestLiveRuns.URL,
                   "provenance": {"file_sha256": rn.collect_provenance()["file_sha256"]}}
            (runs / m).mkdir(parents=True, exist_ok=True)
            (runs / m / "config.json").write_text(json.dumps({**cfg, **(change if m == "gemma4" else {})}))

    def test_formal_report_refuses_before_opening_hidden(self) -> None:
        inst, runs, instances = self._pool("formal")
        c = instances[0]
        write_attempt(runs / "qwen4" / c["rq2_family"] / "deep" / c["case"], [OSM_CALL])
        with mock.patch.object(an, "score_attempt", side_effect=AssertionError("hidden opened")):
            with mock.patch.object(an, "assert_v3_depth_prereg_ready", side_effect=SystemExit("REFUSED: no tag")) as gate:
                with self.assertRaisesRegex(SystemExit, "no tag"):
                    an.formal_report(inst, runs)
            gate.assert_called_once_with(True)
            with mock.patch.object(an, "assert_v3_depth_prereg_ready"):
                with self.assertRaisesRegex(SystemExit, "qwen4: config.json is missing"):
                    an.formal_report(inst, runs)
                self._write_configs(inst, runs)
                with self.assertRaisesRegex(SystemExit, "1 of 576"):
                    an.formal_report(inst, runs)
        with self.assertRaisesRegex(SystemExit, "not v3_depth_pilot"):
            an.pilot_report(inst, runs)

    def test_formal_report_checks_where_the_runs_come_from(self) -> None:
        inst, runs, _ = self._pool("formal")
        self._write_configs(inst, runs)
        got = an.check_run_provenance(inst, runs)
        self.assertEqual(got["tag"], "prereg-v3-depth")
        self.assertEqual(got["instances_manifest_file_sha256"], hashlib.sha256((inst / "manifest.json").read_bytes()).hexdigest())
        self.assertEqual(got["config_sha256"], {m: hashlib.sha256((runs / m / "config.json").read_bytes()).hexdigest() for m in an.MODELS})
        self.assertRegex(got["git_head"], r"^[0-9a-f]{40}$")
        files = rn.collect_provenance()["file_sha256"]
        for change, why in [
            ({"mode": "v3_depth_pilot_unscored"}, "mode"), ({"profile": "qwen4"}, "profile"),
            ({"instances_manifest_file_sha256": "0" * 64}, "manifest"), ({"n_jobs": 32}, "n_jobs"),
            ({"model_override": "other"}, "model_override"), ({"provenance": {}}, "eval_kernel.py"),
            ({"api_base_url": "http://127.0.0.1.example.org/v1/chat/completions"}, "not a local address"),
            ({"api_base_url": None}, "not a local address"),
            ({"provenance": {"file_sha256": {**files, "policy.py": "0"}}}, "gemma4: ran with a different policy.py"),
        ]:
            self._write_configs(inst, runs, **change)
            with self.assertRaisesRegex(SystemExit, why) as cm:
                an.check_run_provenance(inst, runs)
            self.assertNotIn("qwen4:", str(cm.exception))
        self.assertNotIn("--allow-partial", {o for a in an.build_arg_parser()._actions for o in a.option_strings})

    def test_formal_report_end_to_end(self) -> None:
        inst, runs, instances = self._pool("formal")
        self._write_configs(inst, runs)
        truth, wrong = {"T1": 100.0, "T2": 200.0}, {"T1": 100.0, "T2": 300.0}
        for c in instances:
            hidden = inst / c["case"] / "hidden"
            hidden.mkdir(parents=True)
            trap = an.N_KEY_TRAP if c["rq2_family"] == "N" else an.S_KEY_TRAP
            (hidden / "truth.json").write_text(json.dumps({"tolerance": {"type": "abs", "value": 1.0}, "answer": truth}))
            (hidden / "audit.json").write_text(json.dumps({"variants": {trap: {"values": wrong}}}))
            (hidden / transit.LOCAL_CLOCK_FILE).write_text(json.dumps({"values": wrong}))
        jobs = an.expected_jobs({"instances": instances}, "formal")
        for i, j in enumerate(jobs):
            ok = j["arm"] == "deep" or j["role"] == "twin" or i % 5 == 0
            write_attempt(an._attempt_dir(runs, j), [OSM_CALL if j["family"] == "N" else GTFS_CALL], answer=truth if ok else wrong)
        broken = next(j for j in jobs if j["arm"] == "deep")
        rejected = {"error": an.rn.HTTP_400_ERROR + " bad request", "llm_turns": 3}
        with mock.patch.object(an, "assert_v3_depth_prereg_ready"):
            for term, cause in (("api_error", {"error": "API error: model not found", "llm_turns": 0}),
                                ("api_error", {**rejected, "llm_turns": 0}),
                                ("context_overflow", {"error": "HTTP 400 context overflow: x", "llm_turns": 0})):
                adir = write_attempt(an._attempt_dir(runs, broken), [OSM_CALL], answer=truth)
                (adir / "result.json").write_text(json.dumps({"termination": term, "attempt_errors": [cause] * 3, "llm_turns": 0}))
                with mock.patch.object(an, "score_attempt", side_effect=AssertionError("hidden opened")):
                    with self.assertRaisesRegex(SystemExit, f"1 runs ended.*\n.*{broken['case']} \\({term}\\)"):
                        an.formal_report(inst, runs)
            write_attempt(an._attempt_dir(runs, broken), [OSM_CALL], answer=truth, termination="api_error",
                          attempt_errors=[rejected] * 3)
            rep, records = an.formal_report(inst, runs)
        self.assertEqual((rep["n_records"], rep["partial_unit_test_only"]), (576, False))
        self.assertEqual(rep["provenance"], an.check_run_provenance(inst, runs))
        failed = [r for r in records if r["arm"] == "deep" and not an.strict_pass(r)]
        self.assertEqual([r["case"] for r in failed], [broken["case"]])
        self.assertEqual(sum(v["k"] for k, v in rep["pass_rate"].items() if k.endswith("/deep")), 255)

    def test_score_attempt_end_to_end(self) -> None:
        inst, runs = self.base / "inst", self.base / "runs"
        truth = {f"T{i}": 100.0 * i for i in range(1, 6)}
        ignore = {**truth, "T5": 420.0}
        hidden = inst / "c1" / "hidden"
        hidden.mkdir(parents=True)
        (hidden / "truth.json").write_text(json.dumps({"tolerance": {"type": "abs", "value": 15.0}, "answer": truth}))
        (hidden / "audit.json").write_text(json.dumps({"variants": {an.N_KEY_TRAP: {"values": ignore}}}))
        job = {"profile": "qwen4", "family": "N", "arm": "shallow", "case": "c1", "pair_id": "N001", "role": "active",
               "city": "vienna", "dst_kind": None, "service_date": None}
        src = "import csv\nR = list(csv.DictReader(open('/work/g/restrictions_parsed.csv')))\n"
        for answer, passed, sub in ((truth, True, None), (ignore, False, "ignored_restrictions"),
                                    ({**truth, "T5": 460.0}, False, "attempted_turn_logic_error")):
            write_attempt(runs / "qwen4/N/shallow/c1", [OSM_CALL, ("python3 s.py", 0, "")], scripts={"s.py": src}, answer=answer)
            rec = an.score_attempt(inst, runs, job)
            self.assertEqual((rec["pass"], rec["failure_subtype"], rec["tool_called"]), (passed, sub, True))

    def test_score_attempt_reads_the_sealed_local_clock_answer(self) -> None:
        inst, runs = self.base / "inst", self.base / "runs"
        hidden = inst / "s1" / "hidden"
        hidden.mkdir(parents=True)
        truth, clock = {"HUB_01": 19, "HUB_02": 20}, {"HUB_01": 22, "HUB_02": 23}
        (hidden / "truth.json").write_text(json.dumps({"tolerance": {"type": "abs", "value": 0.1}, "answer": truth}))
        (hidden / "audit.json").write_text(json.dumps({"variants": {an.S_KEY_TRAP: {"values": {"HUB_01": 16, "HUB_02": 15}}}}))
        (hidden / transit.LOCAL_CLOCK_FILE).write_text(json.dumps({"values": clock}))
        job = {"profile": "qwen4", "family": "S", "arm": "shallow", "case": "s1", "pair_id": "S001", "role": "active",
               "city": "vienna", "dst_kind": "spring", "service_date": "20290325"}
        write_attempt(runs / "qwen4/S/shallow/s1", [GTFS_CALL, ("python3 s.py", 0, "")],
                      scripts={"s.py": "t = datetime.combine(d, time(0), tzinfo=ZoneInfo(tz)) + timedelta(seconds=s)\n"}, answer=clock)
        self.assertEqual(an.score_attempt(inst, runs, job)["failure_subtype"], "local_clock")
        # An autumn instance: both wrong methods give the same counts.
        (hidden / "audit.json").write_text(json.dumps({"variants": {an.S_KEY_TRAP: {"values": clock}}}))
        self.assertEqual(an.score_attempt(inst, runs, job)["failure_subtype"], "naive_midnight")


if __name__ == "__main__":
    unittest.main(verbosity=1)

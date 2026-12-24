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
from pathlib import Path
from unittest import mock

import httpx

REPO_ROOT = Path(__file__).resolve().parent.parent
for _p in (REPO_ROOT, REPO_ROOT / "scripts"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import analyze_rq2_v3_depth as an  # noqa: E402
import run_rq2_v3_depth as rn  # noqa: E402
import verify_v3_depth_offline as ver  # noqa: E402
from benchmarks import gen_v3_depth as gen  # noqa: E402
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
            row = {"service_date": day, "gtfs_time": t, "agency_timezone": "Europe/Vienna"}
            return ver._instant(row, mode).strftime("%d %H:%M")

        self.assertEqual(at("rule", "20240331", "01:00:00"), "30 23:00")
        self.assertEqual(at("local_noon_minus_12h", "20240331", "01:00:00"), "31 00:00")
        self.assertEqual(at("midnight_utc_plus_seconds", "20240331", "04:00:00"), "31 03:00")
        # After the switch the clock reading is right again; only the early trips give it away in spring.
        self.assertEqual(at("rule", "20240331", "04:00:00"), at("local_clock", "20240331", "04:00:00"))
        self.assertEqual((at("rule", "20240331", "00:03:00"), at("local_clock", "20240331", "00:03:00")), ("30 22:03", "30 23:03"))
        row = {"service_date": "20240331", "gtfs_time": "02:30:00", "agency_timezone": "Europe/Vienna"}
        self.assertIsNone(ver._instant(row, "local_clock_drop_nonexistent"))
        for mode in ver.MODES["S"]:
            self.assertEqual(at(mode, "20240324", "04:00:00"), "24 03:00")

    def test_generator_and_verifier_agree_on_wrong_methods(self) -> None:
        self.assertEqual(set(gen.S_WRONG_METHODS), set(ver.S_WRONG) - {"local_noon_minus_12h/late_utc"})
        for tz in ("Europe/Vienna", "Europe/Helsinki", "Australia/Melbourne"):
            for day in ("20240331", "20241027", "20241006", "20240407", "20240324"):
                for minute in range(0, 28 * 60, 7):
                    t = f"{minute // 60:02d}:{minute % 60:02d}:00"
                    row = {"service_date": day, "gtfs_time": t, "agency_timezone": tz}
                    args = (gen.datetime.strptime(day, "%Y%m%d"), gen.timedelta(minutes=minute), gen.ZoneInfo(tz))
                    for name, fn in gen.S_WRONG_METHODS.items():
                        self.assertEqual(fn(*args), ver._instant(row, name), (tz, day, t, name))
                    self.assertEqual(ver._instant(row, "local_clock"), ver._instant(row, "local_noon_minus_12h/late_utc"))


class TestGenerator(unittest.TestCase):
    def test_seed_plan(self) -> None:
        gen.register_runtime_bands()
        formal, pilot = gen.MODE_SPECS["formal"], gen.MODE_SPECS["pilot"]
        self.assertEqual((formal["n_seeds"][0], formal["n_seeds"][-1], len(formal["n_seeds"])), (7840, 7871, 32))
        self.assertEqual((formal["s_seeds"][0], formal["s_seeds"][-1], len(formal["s_seeds"])), (7872, 7903, 32))
        self.assertEqual((formal["backups"][0], formal["backups"][-1]), (7904, 7999))
        used = [s for m in (pilot, formal) for k in ("n_seeds", "s_seeds", "backups") for s in m[k]]
        self.assertEqual(sorted(used), list(range(7820, 8000)))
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
            with self.assertRaisesRegex(SystemExit, "below /tmp"):
                gen.generate("offline-check", Path("/nonexistent/pool"))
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

    def test_backup_seed_order_and_frozen_patch(self) -> None:
        b = gen.BackupSeeds(list(range(7160, 7200)), by_city=True)
        self.assertEqual([b.next(1), b.next(2), b.next(1), b.next(4)], [7160, 7161, 7164, 7163])
        shared = gen.BackupSeeds([1, 2], by_city=False)
        self.assertEqual([shared.next(3), shared.next(1)], [1, 2])
        with self.assertRaisesRegex(RuntimeError, "exhausted"):
            shared.next(1)
        from benchmarks import gen_rq2_rns as g

        before = g._discover_dst_dates
        plain = before("Europe/Vienna", 2029, 2029)
        with gen.dst_dates_one_week_earlier():
            moved = g._discover_dst_dates("Europe/Vienna", 2029, 2029)
        self.assertIs(g._discover_dst_dates, before)
        self.assertEqual([k for _, k in plain], [k for _, k in moved])
        self.assertEqual(plain[0][0], "20290325")
        self.assertEqual(moved[0][0], "20290318")


    def test_early_trips_wrap_only_the_two_files(self) -> None:
        from benchmarks import gen_rq2_rns as g

        before = g._write_csv
        trips = [{"route_id": f"R{h}", "service_id": "S2", "trip_id": f"TF_{h}"} for h in ("01", "02")]
        times = [{"trip_id": f"TF_{h}", "arrival_time": "00:00:00", "departure_time": "00:00:00", "stop_id": f"ST_{h}",
                  "stop_sequence": 1} for h in ("01", "02")]
        with tempfile.TemporaryDirectory() as td:
            for enabled in (True, False):
                with gen.early_trips_written(enabled):
                    for feed in ("op_alpha", "op_beta"):
                        g._write_csv(Path(td) / feed / "trips.txt", list(trips[0]), trips)
                        g._write_csv(Path(td) / feed / "stop_times.txt", list(times[0]), times)
                self.assertIs(g._write_csv, before)
                n = {f: len((Path(td) / f / "stop_times.txt").read_text().splitlines()) - 1 for f in ("op_alpha", "op_beta")}
                self.assertEqual(n, {"op_alpha": 2 + (12 if enabled else 0), "op_beta": 2})
        self.assertEqual((len(trips), len(times)), (2, 2))
        rows = gen.add_early_trips(Path("op_alpha/stop_times.txt"), times)
        self.assertEqual([r["departure_time"] for r in rows if r["trip_id"].startswith("TN_01")],
                         ["00:03:00", "00:13:00", "00:06:00", "00:16:00", "00:09:00", "00:19:00"])
        self.assertEqual([r["trip_id"].split("_")[1] for r in rows], ["01"] * 7 + ["02"] * 7)

    def test_s_pairs_reject_every_wrong_method(self) -> None:
        """A burned spring pair is accepted with the early trips and rejected without them."""
        with tempfile.TemporaryDirectory() as td, warnings.catch_warnings():
            warnings.simplefilter("ignore", ResourceWarning)  # unclosed files in the frozen generator
            job = {"family": "S", "position": 1, "seed": 7260, "seed_band": "rq2_confirmatory",
                   "year_key": "v3_depth_offline", "ch_occ": 0, "staging": f"{td}/a"}
            ok = gen._s_pair_job(job)
            self.assertTrue(ok["ok"], ok.get("reason"))
            self.assertEqual(ok["info"]["early_trips_per_hub"], 3)
            for role in ("active", "twin"):
                case = Path(ok[f"{role}_dir"])
                truth = json.loads((case / "hidden/truth.json").read_text())["answer"]
                sealed = json.loads((case / "hidden/local_clock.json").read_text())["values"]
                self.assertEqual(sealed == truth, role == "twin")
                self.assertEqual(ver.early_trip_problems(case, True), [])
                self.assertTrue(ver.early_trip_problems(case, False))
            with mock.patch.object(gen, "EARLY_TRIP_SECONDS", ()):
                bad = gen._s_pair_job({**job, "staging": f"{td}/b"})
        self.assertFalse(bad["ok"])
        self.assertIn("local_clock", bad["reason"])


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
        rep = self.run_pilot()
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
        rep = self.run_pilot()
        self.assertEqual((rep["terminations"], rep["n_to_rerun"]), ({"final": 30, "context_overflow": 2}, 0))
        self.assertEqual(set(self.requests), {at_once, mixed})

    def test_transport_errors_are_repeated_on_resume(self) -> None:
        with mock.patch.object(rn, "evaluate_attempt", side_effect=OSError("no container")):
            rep = self.run_pilot()
        self.assertEqual((rep["terminations"], rep["n_to_rerun"]), ({"transport_error": 32}, 32))
        self.assertEqual(self.results(self.cases[0])[0]["attempt_errors"],
                         [{"error": "OSError: no container", "llm_turns": 0}] * 3)
        self.assertEqual(self.run_pilot()["terminations"], {"final": 32})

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
        for word in ("维也纳", "柏林", "墨尔本", "秋季", "赫尔辛基"):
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
                    err = [("python3 -c 'x'", 1, "Traceback (most recent call last)\n  d = r['way_id']\nKeyError: 'way_id'")] if i == 0 else []
                    write_attempt(runs / prof / c["rq2_family"] / arm / c["case"], [call, *err], answer={"T": 1},
                                  seconds=100.0, started_at=1000.0 + i, finished_at=1100.0 + i)
        real_read = Path.read_text

        def guarded(self: Path, *a, **k):
            assert "hidden" not in self.parts and self.name != "answer.json", self
            return real_read(self, *a, **k)

        with mock.patch.object(Path, "read_text", guarded):
            rep = an.pilot_report(inst, runs)
        self.assertEqual((rep["n_runs"], rep["n_expected"]), (64, 64))
        self.assertEqual(rep["invocation_rate"]["deep/N"], {"k": 16, "n": 16, "rate": 1.0})
        self.assertEqual(rep["deep_output_read_rate"]["N"]["k"], 0)
        self.assertEqual(rep["shallow_format_errors"]["N"]["output_parse_error"], 2)
        self.assertAlmostEqual(rep["cu"]["cu_total"]["qwen4"], 115 / 3600 * an.CU_PER_HOUR)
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
            (hidden / gen.LOCAL_CLOCK_FILE).write_text(json.dumps({"values": wrong}))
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
        (hidden / gen.LOCAL_CLOCK_FILE).write_text(json.dumps({"values": clock}))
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

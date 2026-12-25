#!/usr/bin/env python3
"""Unit tests of the tool-depth analysis: synthetic records and hand-written trajectories only."""

from __future__ import annotations

import copy
import hashlib
import json
import re
import sys
import tempfile
import unittest
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parent.parent
for _p in (REPO_ROOT, REPO_ROOT / "scripts"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import analyze_rq2_v3_depth as an  # noqa: E402
import analyze_rq2_v3_depth_traces as tr  # noqa: E402
import run_rq2_v3_depth as rn  # noqa: E402
from benchmarks import gen_v3_depth as gen  # noqa: E402
from benchmarks import gen_v3_depth_transit as transit  # noqa: E402
from benchmarks import v3_depth_gate as gate  # noqa: E402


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
                            "tool_called": True, "tool_completed": True, "failure": None, "llm_turns": 5,
                            "last_reply_s": 100.0, "attempt_number": 1,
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

    def test_zero_standard_error_has_neither_p_nor_interval(self) -> None:
        for r in (an.welch_two_family_test([1.0] * 32, [1.0] * 32), an.one_sample_t([0.5] * 5)):
            self.assertEqual((r["flag"], r["p_one_sided"], r["ci95"], r["t"]), ("zero_standard_error", None, None, None))
        t = an.gated_tests(pairs_from([1.0] * 32, [0.0] * 32, [1.0] * 32, [0.0] * 32))
        self.assertEqual([t[k]["status"] for k in an.TESTS], ["not_passed"] + ["gated_not_tested"] * 3)
        self.assertEqual(an.select_conclusion(t)["row"], "h1_not_passed")

    def test_one_constant_family_leaves_the_pooled_tests_alone(self) -> None:
        half = [0.0] * 16 + [0.5] * 16
        t = an.gated_tests(pairs_from([0.5] * 32, [0.0] * 32, half, [0.0] * 32))
        for k in ("H1", "H2"):
            self.assertAlmostEqual(t[k]["estimate"], 0.375)
            self.assertAlmostEqual(t[k]["se"], 0.022451, places=6)
            self.assertAlmostEqual(t[k]["df"], 31.0)
            self.assertEqual((t[k]["status"], t[k]["flag"]), ("passed", None))
        n, s = t["H3_N"], t["H3_S"]
        self.assertEqual((n["p_one_sided"], n["holm_p"], n["holm_level"], n["status"]), (None, 1.0, 0.025, "not_passed"))
        self.assertEqual((s["holm_level"], s["status"]), (0.0125, "passed"))
        # A p value between the two levels is not enough: the other family keeps its place.
        weak = [1.0] * 9 + [-1.0] * 2 + [0.0] * 21
        t = an.gated_tests(pairs_from([0.5] * 32, [0.0] * 32, weak, [0.0] * 32))
        self.assertTrue(0.0125 < t["H3_S"]["p_one_sided"] < 0.025)
        self.assertEqual([t[k]["status"] for k in an.TESTS], ["passed", "passed", "not_passed", "not_passed"])

    def test_bounded_mean_against_hand_calculation(self) -> None:
        self.assertAlmostEqual(an.bounded_mean_p([1.0, 1.0], -1.0), 4 / (1.25**2 + 1.5**2 + 1.75**2 + 1.95**2))
        self.assertAlmostEqual(an.bounded_mean_p([2.0, -1.0], -2.0), 4 / (1.25 * 0.875 + 1.5 * 0.75 + 1.75 * 0.625 + 1.95 * 0.525))
        self.assertEqual(an.bounded_mean_p([0.0] * 32, -1.0), 1.0)
        with self.assertRaises(ValueError):
            an.bounded_mean_p([-1.5], -1.0)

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
        self.assertEqual({t[k]["status"] for k in an.TESTS}, {"passed"})
        self.assertEqual(c["row"], "h1_h2_both_families")
        self.assertEqual(sorted(t[f"H3_{f}"]["holm_level"] for f in an.FAMILIES), [0.0125, 0.025])

    def test_wording_of_the_conclusions(self) -> None:
        """Every sentence of the table in the preregistration, and nothing beyond it."""
        self.assertEqual({k: (c["may_write"], c["must_not_write"]) for k, c in an.CONCLUSIONS.items()}, {
            "h1_h2_both_families": (
                "两族平均，深工具在起作用题上通过率更高；两族各自的增益都在起作用题上更大。写明比较的是在共同提供关键句和使用提示下的两版工具",
                "每一族的深工具都更好（分族的 A 没有检验）；所有任务、工具或文字写法都如此"),
            "h1_h2_one_family": (
                "两族平均的增益在起作用题上更大；只有通过的那一族单独得到支持，另一族列估计和区间",
                "两族都成立；两族效应不同（一个显著、另一个不显著不能证明这一点）"),
            "h1_h2_no_family": (
                "两族平均的增益在起作用题上更大，不能归到具体哪一族",
                "在 N 上成立，或在 S 上成立"),
            "h1_only": (
                "两族平均，深工具在起作用题上通过率更高；没有确认增益随规则是否改变答案而变。H3 没有检验",
                "增益来自关键规则"),
            "h1_not_passed": (
                "没有检出两族平均的增益，列 A 的估计和区间。H2、H3 没有检验",
                "没有作用；用 A 的区间否定双重差分"),
        })

    def test_h1_passes_h2_fails(self) -> None:
        t, c = self.run_case(spread(24), list(reversed(spread(24))), spread(24), list(reversed(spread(23))))
        self.assertEqual((t["H1"]["status"], t["H2"]["status"]), ("passed", "not_passed"))
        self.assertEqual({t[f"H3_{f}"]["status"] for f in an.FAMILIES}, {"gated_not_tested"})
        self.assertEqual(c["row"], "h1_only")

    def test_h2_passes_no_family(self) -> None:
        # Each family alone: mean 5/32, just short of the first Holm level; together significant.
        act = [1.0] * 9 + [-1.0] * 2 + [0.0] * 21
        t, c = self.run_case(act, [0.0] * 32, act, [0.0] * 32)
        self.assertEqual((t["H1"]["status"], t["H2"]["status"]), ("passed", "passed"))
        self.assertTrue(all(0.0125 < t[f"H3_{f}"]["p_one_sided"] < 0.025 for f in an.FAMILIES))
        self.assertEqual({t[f"H3_{f}"]["status"] for f in an.FAMILIES}, {"not_passed"})
        self.assertEqual(c["row"], "h1_h2_no_family")

    def test_pure_workload_in_s_is_not_credited(self) -> None:
        # N: rule effect. S: active = twin = +15 points, i.e. workload only.
        work = [0.5] * 9 + [0.0] * 23 + []
        work[9] = 0.5
        shifted = work[16:] + work[:16]
        self.assertAlmostEqual(sum(work) / 32, 0.15, delta=0.01)
        t, c = self.run_case(spread(44), spread(4), work, shifted)
        self.assertEqual((t["H1"]["status"], t["H2"]["status"], t["H3_N"]["status"]), ("passed",) * 3)
        self.assertEqual(t["H3_S"]["status"], "not_passed")
        self.assertGreater(t["H3_S"]["p_one_sided"], 0.4)
        self.assertEqual((c["row"], c["families_passed"]), ("h1_h2_one_family", ["N"]))

    def test_one_family_only(self) -> None:
        t, c = self.run_case(spread(2), spread(2), spread(50), spread(2))
        self.assertEqual((c["row"], c["families_passed"]), ("h1_h2_one_family", ["S"]))

    def test_h1_fails(self) -> None:
        small = [0.5, -0.5] * 16
        wide = [1.0] * 11 + [-1.0] * 8 + [0.0] * 13
        for x in (small, wide):
            t, c = self.run_case(x, x, x, x)
            self.assertEqual((c["row"], c["pooled_did_size"]), ("h1_not_passed", None))
            self.assertEqual((t["H2"]["status"], t["H3_N"]["status"]), ("gated_not_tested",) * 2)

    def test_fifteen_points_describe_the_pooled_difference_only(self) -> None:
        def label(low: float, high: float, status: str = "passed") -> str | None:
            return an.effect_size_label({"status": status, "ci95": [low, high]})

        self.assertEqual([label(0.16, 0.4), label(0.01, 0.14), label(0.1, 0.2)], ["at_least_15", "below_15", "undetermined"])
        # An end exactly at 15 points decides nothing, and the comparison does not round.
        self.assertEqual([label(0.15, 0.4), label(0.01, 0.15), label(0.15, 0.15)], ["undetermined"] * 3)
        self.assertEqual([label(0.1500001, 0.4), label(0.01, 0.1499999)], ["at_least_15", "below_15"])
        self.assertEqual(label(-0.1, 0.1, "not_passed"), "below_15")
        self.assertIsNone(label(0.2, 0.4, "gated_not_tested"))
        self.assertIsNone(an.effect_size_label({"status": "not_passed", "ci95": None}))
        zero = [0.0] * 32
        for halves, word in ((44, "至少 15 点"), (6, "小于 15 点"), (12, "大小未定")):
            _, c = self.run_case(spread(halves), zero, spread(halves), zero)
            self.assertEqual(c["pooled_did_size_wording"], word)

    def test_conservative_check_walks_the_same_gate(self) -> None:
        zero = [0.0] * 32
        strong = pairs_from(spread(40), zero, spread(44), zero)
        t = an.gated_tests(strong)
        got = an.conservative_check(strong, t)
        self.assertEqual({r["status"] for r in got.values()}, {"passed"})
        self.assertEqual({r["wording"] for r in got.values()}, {"在题对相互独立的假设下，这项结论也不依赖 t 近似"})
        self.assertEqual([got[k]["n"] for k in an.TESTS], [64, 64, 32, 32])
        self.assertEqual([got[k]["lower_bound"] for k in an.TESTS], [-1.0, -2.0, -2.0, -2.0])
        # H1 is confirmed, H2 is not, so H3 is not reached although its own p value would do.
        mixed = pairs_from(spread(12), zero, spread(8), zero)
        t = an.gated_tests(mixed)
        self.assertEqual({t[k]["status"] for k in an.TESTS}, {"passed"})
        got = an.conservative_check(mixed, t)
        self.assertEqual([got[k]["status"] for k in an.TESTS], ["passed", "not_passed", "gated_not_tested", "gated_not_tested"])
        self.assertEqual([got[k]["wording"] for k in an.TESTS[1:]], ["名义检验支持该方向，保守复核未确认"] * 3)
        # Nothing is said about a test that did not pass in the first place.
        none = pairs_from(*[[0.5, -0.5] * 16] * 4)
        self.assertEqual({r["wording"] for r in an.conservative_check(none, an.gated_tests(none)).values()}, {None})

    def test_all_tests_pass_while_one_family_gets_worse(self) -> None:
        """The example of the design: the transit difference is positive only because the twins lose more."""
        def recs(fam: str, role: str, better: int, worse: int) -> list[dict]:
            out = []
            for i in range(32):
                for m in an.MODELS:
                    for arm in rn.arms_for(fam, role, "formal"):
                        base = m == "qwen4"  # one model passes always, the other makes the difference
                        ok = base or (arm == "deep" and i < better) or (arm != "deep" and i < worse)
                        out.append({"profile": m, "family": fam, "arm": arm, "role": role, "pair_id": f"{fam}{i:02d}", "case": f"{fam}{i}{role}",
                                    "city": "vienna", "dst_kind": "spring" if fam == "S" else None, "termination": "final",
                                    "pass": ok, "completion_tokens": 10, "llm_turns": 5})
            return out

        rep = an.analyze_records([*recs("N", "active", 24, 0), *recs("N", "twin", 0, 0), *recs("S", "active", 0, 4), *recs("S", "twin", 0, 20)])
        self.assertEqual({r["status"] for r in rep["tests"].values()}, {"passed"})
        fam = rep["families"]["S"]
        self.assertEqual([fam[k]["estimate"] for k in "ATI"], [-0.0625, -0.3125, 0.25])
        self.assertEqual(fam["runs_by_winner"]["active"], {"only_deep": 0, "only_shallow": 4, "both": 32, "neither": 28})
        text = an.render_text(rep)
        self.assertIn("公交时刻（S）的起作用题上，深版的通过率比浅版低 6.25 点", text)
        self.assertIn("-6.25 [", text)
        may = rep["conclusion"]["may_write"]
        self.assertIn("两族平均", may)
        self.assertNotIn("每一族", may)
        self.assertIn("每一族的深工具都更好（分族的 A 没有检验）", rep["conclusion"]["must_not_write"])


class TestFormalAnalysis(unittest.TestCase):
    R = rates((8, 28, 26, 28), (6, 28, 26, 29))

    def test_full_report(self) -> None:
        recs = make_records(self.R)
        self.assertEqual(len(recs), 576)
        rep = an.analyze_records(recs)
        self.assertEqual(rep["n_pairs"], {"N": 32, "S": 32})
        self.assertAlmostEqual(rep["tests"]["H1"]["estimate"], ((28 - 8) + (28 - 6)) / 64)
        self.assertAlmostEqual(rep["tests"]["H2"]["estimate"], ((28 - 8 - 2) + (28 - 6 - 3)) / 64)
        ex = rep["extra_arm"]
        self.assertEqual((ex["n_pairs"], ex["pass_rate"]["shallow_clear"]["both_models"]["k"]), (32, 40))
        self.assertEqual({k: round(32 * v["estimate"]) for k, v in ex["contrasts"].items()},
                         {"clear_minus_shallow": 14, "deep_minus_clear": 8, "deep_minus_shallow": 22})
        self.assertEqual(ex["reading"], "只列配对差和区间，没有事先定的数值界限")
        self.assertNotIn("p_one_sided", json.dumps(ex))
        self.assertEqual(set(rep["sensitivity"]["s_by_transition"]), {"spring", "fallback"})
        json.dumps(rep)
        text = an.render_text(rep)
        for f in ("路网（N）", "公交时刻（S）"):
            self.assertRegex(text, rf"\| {re.escape(f)} \| [+-][\d.]+ \[")
        self.assertNotRegex(text, r"None|nan|h1_h2|not_passed")

    def test_tables_of_the_differences(self) -> None:
        rep = an.analyze_records(make_records(self.R))
        for f in an.FAMILIES:
            table, pairs = rep["families"][f]["a_by_t"], rep["pairs"][f]
            self.assertEqual(table["values"], [-1, -0.5, 0, 0.5, 1])
            self.assertEqual(sum(map(sum, table["rows_a_columns_t"])), 32)
            self.assertEqual(table["rows_a_columns_t"][4][2], sum((p["act"], p["twin"]) == (1, 0) for p in pairs))
            self.assertEqual(sum(rep["families"][f]["i_values"].values()), 32)
            self.assertEqual(rep["families"][f]["i_values"].get("0.5", 0), sum(p["did"] == 0.5 for p in pairs))

    def test_blocks_follow_the_first_start_of_a_pair(self) -> None:
        recs = make_records(self.R)
        self.assertIsNone(an.analyze_records(recs)["time_blocks"])
        order = sorted({(r["family"], r["pair_id"]) for r in recs}, key=lambda k: (k[1][1:], k[0]))  # N001, S001, N002, ...
        day = datetime(2027, 1, 1, tzinfo=timezone.utc)
        for i, r in enumerate(recs):
            k = order.index((r["family"], r["pair_id"]))
            # The second model runs a day later; only the earliest start of a pair counts.
            r["first_started_at"] = (day + timedelta(minutes=k, seconds=i % 7, days=r["profile"] == "gemma4")).isoformat()
        rep = an.analyze_records(recs)
        blocks = rep["time_blocks"]
        self.assertEqual([(b["all"]["n_pairs"], b["N"]["n_pairs"], b["S"]["n_pairs"]) for b in blocks], [(16, 8, 8)] * 4)
        first = [p for f in an.FAMILIES for p in rep["pairs"][f] if p["pair_id"][1:] <= "008"]
        self.assertAlmostEqual(blocks[0]["all"]["A"], sum(p["act"] for p in first) / 16)
        self.assertAlmostEqual(blocks[0]["all"]["I"], blocks[0]["all"]["A"] - blocks[0]["all"]["T"])
        self.assertAlmostEqual(sum(b["N"]["A"] for b in blocks) / 4, rep["families"]["N"]["A"]["estimate"])
        self.assertIn("按时间分块", an.render_text(rep))

    def test_sensitivity_variants(self) -> None:
        recs = make_records(self.R)
        late = next(r for r in recs if r["arm"] == "deep" and r["role"] == "active" and r["family"] == "N" and r["pass"])
        again = next(r for r in recs if r["arm"] == "deep" and r["role"] == "active" and r["family"] == "S" and r["pass"])
        out_of_steps = next(r for r in recs if r["arm"] == "shallow" and r["family"] == "N" and not r["pass"])
        # The last turn began at 899 s and came back at 930 s: in budget, and late in the sensitivity check only.
        late.update(last_reply_s=930.0)
        again.update(attempt_number=2, repeat_reasons=["transport_error"])
        out_of_steps.update({"pass": True, "termination": "max_steps"})
        for i, r in enumerate(recs):
            r["city"] = gen.CITIES[int(r["pair_id"][1:]) % 4]
        recs[0]["last_reply_s"] = None
        rep = an.analyze_records(recs)
        self.assertTrue(an.strict_pass(late))
        s, h1 = rep["sensitivity"], rep["tests"]["H1"]["estimate"]
        self.assertEqual([s[k]["n_runs_changed"] for k in ("late_reply_counts_as_failed", "repeated_run_counts_as_failed", "answer_only")], [1, 1, 1])
        self.assertEqual(s["late_reply_counts_as_failed"]["n_runs_without_time"], 1)
        for k in ("late_reply_counts_as_failed", "repeated_run_counts_as_failed"):
            self.assertAlmostEqual(s[k]["tests"]["H1"]["estimate"], h1 - 1 / 128)
        self.assertEqual(set(s["leave_one_city_out"]), set(gen.CITIES))
        self.assertEqual(s["leave_one_city_out"]["vienna"]["H3_N"]["n"], 24)
        self.assertEqual(rep["repeated_runs"]["S/deep/" + again["profile"]],
                         {"n_runs": 64, "n_repeated": 1, "reasons": {"transport_error": 1}})
        # The bootstrap is an appendix and takes part in no wording.
        self.assertIn("appendix_pair_bootstrap_ci95", s)

    def test_token_usage_that_cannot_be_compared_is_counted(self) -> None:
        recs = make_records(self.R)
        pick = [r for r in recs if r["family"] == "N" and r["role"] == "active" and r["profile"] == "qwen4"]
        pick[0]["completion_tokens"] = None  # shallow run of the first pair
        pick[1]["completion_tokens"] = 0     # deep run of the same pair
        next(r for r in pick[2:] if r["arm"] == "deep")["completion_tokens"] = 0
        got = an.token_ratio(recs)
        self.assertEqual(got["N"], {"n": 126, "gmr": got["N"]["gmr"], "n_left_out": 2, "runs_missing": 1, "runs_zero": 2})
        self.assertAlmostEqual(got["N"]["gmr"], 0.5)
        self.assertEqual((got["N/twin"]["n"], got["N/twin"]["n_left_out"], got["S"]["n_left_out"]), (64, 0, 0))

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
        with self.assertRaisesRegex(SystemExit, "transport_error"):
            an.analyze_records(broken)
        rejected = [{"error": an.rn.HTTP_400_ERROR + " x", "llm_turns": 2, "launch_id": "a"}] * 3
        for first in ({**rejected[0], "error": "API error: not found"}, {**rejected[0], "llm_turns": 0}, {**rejected[0], "launch_id": "b"}):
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
        broken[0].update(attempt_errors=[{"error": "HTTP 400 context overflow: x", "llm_turns": 0, "launch_id": "a"}] * 3, llm_turns=0)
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
    (adir / "result.json").write_text(json.dumps({"termination": termination, "llm_turns": 3, "attempt_number": 1, **extra}), encoding="utf-8")
    if answer is not None:
        (adir / "answer.json").write_text(json.dumps(answer), encoding="utf-8")
    for name, src in (scripts or {}).items():
        (adir / name).write_text(src, encoding="utf-8")
    return adir


def write_attempts_log(runs: Path, jobs: list[dict], **more: list[dict]) -> None:
    """attempts.jsonl of both models: one finished attempt per job, plus `more[case]` rows before it."""
    for m in {j["profile"] for j in jobs}:
        rows = []
        for i, j in enumerate(j for j in jobs if j["profile"] == m):
            run = {"run": f"{j['family']}/{j['arm']}/{j['case']}"}
            before = [{**run, **r} for r in more.get(j["case"], ())]
            n = 1 + sum(r["event"] == "start" for r in before)
            at = f"2027-01-01T{i // 60:02d}:{i % 60:02d}:00.000+00:00"
            rows += [*before, {**run, "event": "start", "attempt_number": n, "started_at": at},
                     {**run, "event": "end", "attempt_number": n, "settled": True, "termination": "final", "llm_turns": 3, "error": None}]
        (runs / m).mkdir(parents=True, exist_ok=True)
        (runs / m / "attempts.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))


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
            ("S", "x = df['origin_iso_local']\n", True),
            ("S", "t = r['gtfs_time']\n", False),
        ]
        for i, (fam, src, want) in enumerate(cases):
            d = write_attempt(self.base / f"a{i}", [OSM_CALL if fam == "N" else GTFS_CALL, run], scripts={"solve.py": src})
            self.assertEqual(tr.deep_output_use(d, fam) == "read", want, src)
        never_run = write_attempt(self.base / "b", [OSM_CALL], scripts={"solve.py": cases[0][1]})
        self.assertEqual(tr.deep_output_use(never_run, "N"), "not_found")
        heredoc = "python3 - <<'EOF'\nprint(open('/work/g/turn_graph.csv').readline())\nEOF"
        self.assertEqual(tr.deep_output_use(write_attempt(self.base / "c", [(heredoc, 0, "")]), "N"), "read")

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
        self.assertTrue(all(tr.has_local_noon_minus_12h(s) for s in bad))
        self.assertFalse(any(tr.has_local_noon_minus_12h(s) for s in good))

    def test_columns_chosen_by_a_variable_have_their_own_state(self) -> None:
        for i, (fam, src, want) in enumerate([
            ("S", "import pandas as pd\ndf = pd.read_csv('/work/s.csv')\nx = pd.read_csv('/work/stop_events.csv').iloc[:, 5]\n", "dynamic_column"),
            ("S", "rows = list(csv.DictReader(open('/work/stop_events.csv')))\nfor col in rows[0]:\n    print(rows[0][col])\n", "dynamic_column"),
            ("S", "key = 'gtfs_time'\nrows = csv.DictReader(open('/work/stop_events.csv'))\nt = [r[key] for r in rows]\n", "not_found"),
            ("S", "col = 'iso_utc'\nt = [r[col] for r in csv.DictReader(open('/work/departures.csv'))]\n", "read"),
            ("N", "import glob\nfor f in glob.glob('/work/g/*.csv'):\n    print(open(f).readline())\n", "dynamic_column"),
            ("N", "rows = open('/work/g/edges.csv').read()\n", "not_found"),
        ]):
            d = write_attempt(self.base / f"d{i}", [OSM_CALL if fam == "N" else GTFS_CALL, ("python3 s.py", 0, "")], scripts={"s.py": src})
            self.assertEqual(tr.deep_output_use(d, fam), want, src)

    def test_origin_taken_from_the_printed_line(self) -> None:
        printed = (GTFS_CALL[0], 0, GTFS_CALL[2].replace("tz=Europe/Vienna |", "tz=Europe/Vienna anchor_utc=2029-03-24T22:00:00Z |"))
        for i, (src, want) in enumerate([("t0 = datetime.fromisoformat('2029-03-24T22:00:00+00:00')\n", True),
                                         ("t0 = datetime(2029, 3, 24, 22, 0, tzinfo=timezone.utc)\n", True), ("BASE = 1869084000\n", True),
                                         ("t0 = datetime(2029, 3, 24, 23, 0, tzinfo=timezone.utc)\n", False)]):
            d = write_attempt(self.base / f"o{i}", [printed, ("python3 s.py", 0, "")], scripts={"s.py": src})
            self.assertEqual(tr.anchor_taken_from_print(d), want, src)
        self.assertFalse(tr.anchor_taken_from_print(write_attempt(self.base / "o", [GTFS_CALL])))

    def test_reading_the_tool_or_its_help(self) -> None:
        for i, (cmd, want) in enumerate([("python3 /work/tools/gtfs_service.py --help", True), ("python3 /work/tools/gtfs_service.py departures -h", True),
                                         ("cat /work/tools/gtfs_service.py", True), (GTFS_CALL[0], False), ("ls --help", False)]):
            d = write_attempt(self.base / f"h{i}", [(cmd, 0, "")])
            call = an.inv.annotate_attempt_invocation_v2(d, "S")
            self.assertEqual(tr.read_tool_source_or_help(d, "gtfs_service.py", call), want, cmd)

    # The window of the examples below: 2029-03-24 23:40 to 2029-03-25 03:30 UTC, service day 2029-03-25.
    T0, T1, DAY = datetime(2029, 3, 24, 23, 40, tzinfo=timezone.utc), datetime(2029, 3, 25, 3, 30, tzinfo=timezone.utc), date(2029, 3, 25)
    HEAD = ("import json, csv\nfrom datetime import datetime, timedelta, timezone\n"
            "t0 = datetime.fromisoformat('2029-03-24T23:40:00+00:00')\nt1 = datetime.fromisoformat('2029-03-25T03:30:00+00:00')\n"
            "rows = list(csv.DictReader(open('/work/stop_events.csv')))\nn = 0\n")
    TAIL = "json.dump({'HUB_01': n}, open('/work/answer.json', 'w'))\n"

    def test_window_filter_is_noted_for_each_service_day(self) -> None:
        both, none, one, unknown = "both_ends", "none", "one_end", "undetermined"
        loop = "for r in rows:\n    t = when(r)\n"
        for body, today, before in [
            (loop + "    if t0 <= t < t1:\n        n += 1\n", both, both),
            (loop + "    if t >= t0 and t < t1:\n        n += 1\n", both, both),
            ("n = sum(1 for r in rows if t0 <= when(r) < t1)\n", both, both),
            ("lo = pd.Timestamp('2029-03-24T23:40:00Z').value / 1e9\nhi = pd.Timestamp('2029-03-25T03:30:00Z').value // 10**9\n"
             "n = int(((ev.epoch_utc >= lo) & (ev.epoch_utc < hi)).sum())\n", both, both),
            # Only the day before is cut to the window, once with the day itself counted in full.
            (loop + "    if r['service_date'] == '20290325':\n        n += 1\n    elif t0 <= t < t1:\n        n += 1\n", none, both),
            (loop + "    if r['service_date'] == '20290324' and t0 <= t < t1:\n        n += 1\n", none, both),
            # A bound that is not a literal of the window, an interval function, an unknown comparison: not `none`.
            (loop + "    if lo <= t < hi:\n        n += 1\n", unknown, unknown),
            ("import bisect\nn = bisect.bisect_left(ts, t1) - bisect.bisect_left(ts, t0)\n", unknown, unknown),
            (loop + "    if (t - t0).total_seconds() < 13800 and t >= t0:\n        n += 1\n", unknown, unknown),
            ("n = len(df.query('t >= @t0 and t < @t1'))\n", unknown, unknown),
        ]:
            self.assertEqual(tr.window_filter([self.HEAD + body + self.TAIL], self.T0, self.T1, self.DAY),
                             {"target_day": today, "previous_day": before}, body)
        head = self.HEAD.replace("t1 = datetime.fromisoformat('2029-03-25T03:30:00+00:00')\n", "")
        self.assertEqual(tr.window_filter([head + loop + "    if t >= t0:\n        n += 1\n" + self.TAIL], self.T0, self.T1, self.DAY),
                         {"target_day": one, "previous_day": one})
        bare = "import json, csv\nrows = list(csv.DictReader(open('/work/stop_events.csv')))\nn = len(rows)\n" + self.TAIL
        self.assertEqual(tr.window_filter([bare], self.T0, self.T1, self.DAY), {"target_day": none, "previous_day": none})
        # Looking at the finished answer, or a script that is not Python, takes nothing away from the one that wrote it.
        good = self.HEAD + loop + "    if t0 <= t < t1:\n        n += 1\n" + self.TAIL
        for other in ("print(json.load(open('/work/answer.json')))\n", "if x:\n        a\n    b  # answer.json\n"):
            self.assertEqual(set(tr.window_filter([good, other], self.T0, self.T1, self.DAY).values()), {both}, other)
            self.assertIsInstance(tr._code_names(other), list)
        for code in ([], ["n = 5\n"], ["import json\nn = 5\n" + self.TAIL], ["print 'x'  # answer.json"]):
            self.assertEqual(set(tr.window_filter(code, self.T0, self.T1, self.DAY).values()), {unknown}, code)

    def found(self, src: str) -> list[str]:
        return tr.equivalent_origins(["tz = ZoneInfo('Europe/Vienna')\n" + src], self.T0, self.DAY)

    def test_right_origins_without_local_noon(self) -> None:
        found = self.found
        self.assertEqual(found("t0 = datetime.fromisoformat('2029-03-24T23:40:00+00:00')\norigin = t0.replace(minute=0)\n"), ["window_start_floored"])
        self.assertEqual(found("origin = datetime(2029, 3, 26, tzinfo=tz).astimezone(timezone.utc) - timedelta(hours=24)\n"), ["next_midnight_minus_24h"])
        self.assertEqual(found("d = date(2029, 3, 25) + timedelta(days=1)\nm = datetime(d.year, d.month, d.day, tzinfo=tz)\n"
                               "origin = m.astimezone(timezone.utc) - timedelta(days=1)\n"), ["next_midnight_minus_24h"])
        for src in ("origin = datetime(2029, 3, 25, 12, tzinfo=tz).astimezone(timezone.utc) - timedelta(hours=12)\n",
                    "origin = datetime(2029, 3, 25, tzinfo=tz).astimezone(timezone.utc)\n",
                    # Without the conversion this is local midnight of the day, which is the common mistake.
                    "origin = datetime(2029, 3, 26, tzinfo=tz) - timedelta(days=1)\n", "origin = noon.replace(minute=0)\n"):
            self.assertEqual(found(src), [], src)

    def test_both_equivalent_routes_in_other_spellings(self) -> None:
        start = "t0 = datetime.fromisoformat('2029-03-24T23:40:00+00:00')\n"
        day = "D = datetime.strptime('20290325', '%Y%m%d').date()\n"
        helper = "DAY = timedelta(days=1)\ndef midnight(d, z):\n    return datetime(d.year, d.month, d.day, tzinfo=z).astimezone(timezone.utc)\n"
        for src, want in [
            (start + "origin = t0.replace(minute=0, second=0, microsecond=0)\n", "window_start_floored"),
            (start + "origin = t0.astimezone(timezone.utc).replace(minute=0, second=0)\n", "window_start_floored"),
            (start + "s = t0.timestamp()\norigin = s - s % 3600\n", "window_start_floored"),
            (start + "s = int(t0.timestamp())\norigin = s // 3600 * 3600\n", "window_start_floored"),
            (start + "HOUR = 3600\norigin = HOUR * (int(t0.timestamp()) // HOUR)\n", "window_start_floored"),
            ("origin = pd.Timestamp('2029-03-24T23:40:00Z').floor('h')\n", "window_start_floored"),
            # The two routes as functions of a script, with the service day as an argument.
            (start + day + helper + "def origin(d, z):\n    return t0.replace(minute=0, second=0) if d == D else midnight(t0.date(), z)\n"
             "o = origin(D, tz)\n", "window_start_floored"),
            (day + helper + "o = midnight(D + DAY, tz) - DAY\n", "next_midnight_minus_24h"),
            (day + helper + "origin = lambda d, z: midnight(d + DAY, z) - DAY\no = origin(D, tz)\n", "next_midnight_minus_24h"),
            (day + "n = D + timedelta(days=1)\nm = datetime.combine(n, time(0), tzinfo=tz)\no = m.timestamp() - 86400\n", "next_midnight_minus_24h"),
        ]:
            self.assertEqual(self.found(src), [want], src)
        # The 12 of a date is not taken for noon; the same number as an hour is.
        for d in (date(2029, 12, 3), date(2029, 3, 12), date(2029, 3, 11)):
            n, t0 = d + timedelta(days=1), datetime(d.year, d.month, d.day, 0, 40, tzinfo=timezone.utc)
            for made, want in ((f"date({d.year}, {d.month}, {d.day}) + timedelta(days=1)", ["next_midnight_minus_24h"]),
                               (f"date({n.year}, {n.month}, {n.day})", ["next_midnight_minus_24h"]),
                               (f"date({n.year}, {n.month}, {n.day}) + timedelta(hours=12)", [])):
                src = f"z = ZoneInfo('Europe/Vienna')\nn = {made}\no = datetime.combine(n, time(0), tzinfo=z).astimezone(timezone.utc) - timedelta(days=1)\n"
                self.assertEqual(tr.equivalent_origins([src], t0, d), want, src)

    def test_ordinary_code_is_no_equivalent_route(self) -> None:
        start = "t0 = datetime.fromisoformat('2029-03-24T23:40:00+00:00')\ns = int(t0.timestamp())\n"
        for src in (
            # Printing a time and counting hours.
            "print(f'{s//3600:02d}:{s%3600//60:02d}')\n", "h, m = s // 3600, s % 3600 // 60\n", "hours = (s - 3600 * 5) // 3600\n",
            "h = s // 3600\nrest = s - h * 60\n", "rest = s % 3600\n", "x = s - s % 60\n", "x = s // 3600 * 60\n", "x = s - r % 3600\n",
            # Local midnight of the window start.
            "a = t0.astimezone(tz).replace(minute=0, hour=0)\n", "a = t0.astimezone(tz).replace(hour=0, minute=0, second=0)\n",
            "a = t0.replace(hour=0, minute=0)\n",
            # Full hours in the local zone are not an instant in UTC.
            "a = t0.astimezone(tz).replace(minute=0)\n",
            # The window start itself.
            "a = (t0 + timedelta(days=1)).astimezone(timezone.utc) - timedelta(days=1)\n",
            "n = t0 + timedelta(days=1)\na = n.astimezone(timezone.utc) - timedelta(days=1)\n",
            "n = (t0 + timedelta(days=1)).astimezone(tz)\na = n.replace(hour=0, minute=0).astimezone(timezone.utc) - timedelta(days=1)\n",
        ):
            self.assertEqual(self.found(start + src), [], src)

    def test_s_failure_records(self) -> None:
        pep = "tz = ZoneInfo(x)\nnoon = datetime(y, m, d, 12, tzinfo=tz)\na = noon - timedelta(hours=12)\n"
        trap, own, open_ = tr.S_KEY_TRAP, "local_clock", {"target_day": "undetermined", "previous_day": "undetermined"}
        kw = {"res": {"termination": "final"}, "role": "active", "arm": "shallow", "answer": {"H": 1},
              "truth": {"answer": {"H": 5}, "tolerance": {"type": "abs", "value": 0.1}},
              "variants": {trap: {"values": {"H": 7}}, "trap_ignore_frequencies": {"values": {"H": 2}}, "valid_x": {"values": {"H": 1}}},
              "local_clock": {"H": 9}, "code": ["ZoneInfo(tz)"], "service_date": "20290325", "dates_requested": {"20290325"}, "window": open_}
        for change, category, methods, evidence in [
            ({}, "undetermined", [], []),
            ({"answer": {"H": 9}}, "local_clock", [own], []),
            ({"answer": {"H": 7}}, "naive_midnight", [trap], []),
            ({"answer": {"H": 7}, "code": [pep]}, "pep495_local_sub12", [trap], ["local_noon_minus_12h"]),
            # Two wrong methods with the same answer: both are listed.
            ({"answer": {"H": 9}, "variants": {trap: {"values": {"H": 9}}}}, "local_clock", [own, trap], []),
            ({"answer": {"H": 2}}, "undetermined", ["trap_ignore_frequencies"], []),
            # On a twin this code gives the right instants, and the deep tool has converted the times already.
            ({"role": "twin", "code": [pep]}, "undetermined", [], []),
            ({"arm": "deep", "code": ["x = int(h) * 3600"]}, "undetermined", [], []),
            ({"code": ["x = int(h) * 3600"]}, "hms_or_tz_error", [], ["no_timezone_conversion"]),
            ({"code": ["datetime.strptime(t, '%H:%M:%S'); ZoneInfo(tz)"], "dates_requested": {"20290324"}}, "wrong_service_date", [],
             ["wrong_service_date", "clock_time_parsing"]),
            ({"window": {**open_, "previous_day": "none"}}, "window_filter", [], ["window_previous_day_none"]),
            ({"res": {"termination": "wall_timeout"}, "answer": {"H": 9}}, "budget_exhausted", [own], []),
        ]:
            got = tr.s_failure_record(**{**kw, **change})
            self.assertEqual((got["category"], got["matching_methods"], got["code_evidence"]), (category, sorted(methods), evidence), change)
            self.assertIn(category, tr.S_CATEGORIES)
        two = tr.s_failure_record(**{**kw, "answer": {"H": 7}, "code": [pep]})
        self.assertEqual(tr.hits(two), [trap, "local_noon_minus_12h"])

    def test_end_and_answer_file_are_separate_notes(self) -> None:
        kw = {"role": "active", "arm": "shallow", "truth": {"answer": {"H": 5}, "tolerance": {"type": "abs", "value": 0.1}}, "variants": {},
              "local_clock": {"H": 9}, "code": ["ZoneInfo(tz)"], "service_date": "20290325", "dates_requested": set(), "window": {}}
        for res, answer, end, file, category in [
            ({"termination": "final"}, {"H": 1}, "submitted", "valid", "undetermined"),
            ({"termination": "final"}, {"H": None}, "submitted", "valid", "undetermined"),
            ({"termination": "final"}, {"X": 1}, "submitted", "key_mismatch", "answer_format"),
            ({"termination": "final"}, {"H": "5"}, "submitted", "malformed", "answer_format"),
            ({"termination": "final"}, "{'H': 5}", "submitted", "malformed", "answer_format"),
            ({"termination": "final"}, [5], "submitted", "malformed", "answer_format"),
            ({"termination": "no_answer"}, None, "no_answer_file", "absent", "no_answer_file"),
            ({"termination": "max_steps"}, None, "step_limit", "absent", "budget_exhausted"),
            ({"termination": "context_overflow"}, {"H": 1}, "context_overflow", "valid", "budget_exhausted"),
            ({"termination": "api_error", "interface_error_after_limit": True}, {"H": 1}, "timed_out", "valid", "budget_exhausted"),
            ({"termination": "api_error", "interface_error_after_limit": False}, {"H": 1}, "rejected_requests", "valid", "rejected_requests"),
        ]:
            got = tr.s_failure_record(res=res, answer=answer, **kw)
            self.assertEqual((got["end"], got["answer_file"], got["category"]), (end, file, category), (res, answer))

    def test_n_failure_records(self) -> None:
        ref = {"T1": 100.0, "T2": 200.0, "T3": 300.0, "T4": 400.0}
        norel = {"T1": 100.0, "T2": 206.0, "T3": 300.0, "T4": 330.0}  # T4 is the restricted target
        trap, only, also = tr.N_KEY_TRAP, "only_restricted_targets", "also_unrestricted_targets"
        kw = {"res": {"termination": "final"}, "role": "active", "arm": "shallow", "answer": {**ref, "T4": 350.0},
              "truth": {"answer": ref, "tolerance": {"type": "abs", "value": 15.0}}, "variants": {trap: {"values": norel}},
              "opened_restrictions": True, "parsed_osm_relations": False, "read_turn_graph": False, "has_code": True}
        for change, category, where in [
            ({}, "attempted_turn_logic_error", only),
            ({"answer": {**ref, "T1": 140.0, "T4": 350.0}}, "global_or_overblock_bug", also),
            ({"answer": {**ref, "T1": None}}, "global_or_overblock_bug", also),
            ({"variants": {trap: {"values": {**norel, "T1": 50.0}}}}, "undetermined", "undetermined"),
            ({"answer": norel}, "ignored_restrictions", only),
            ({"opened_restrictions": False}, "ignored_restrictions", only),
            ({"opened_restrictions": False, "has_code": False}, "attempted_turn_logic_error", only),
            ({"opened_restrictions": False, "parsed_osm_relations": True}, "attempted_turn_logic_error", only),
            ({"arm": "deep", "opened_restrictions": False, "read_turn_graph": True}, "attempted_turn_logic_error", only),
            ({"res": {"termination": "wall_timeout"}}, "budget_exhausted", only),
            # Twins get the same notes and no verdict about their graph.
            ({"role": "twin", "opened_restrictions": False}, "undetermined", None),
            ({"role": "twin", "variants": {"valid_ignore_turn_restrictions": {"values": ref}}}, "undetermined", None),
            ({"answer": {**ref, "T9": 1.0}}, "answer_format", None),
        ]:
            got = tr.n_failure_record(**{**kw, **change})
            self.assertEqual((got["category"], got["wrong_targets"]), (category, where), change)
            self.assertIn(category, tr.N_CATEGORIES)
        both = tr.n_failure_record(**{**kw, "answer": norel, "opened_restrictions": False,
                                      "variants": {trap: {"values": norel}, "trap_undirected": {"values": norel}}})
        self.assertEqual(tr.hits(both), [trap, "trap_undirected", "restrictions_untouched"])

    def test_errors_in_reading_the_shallow_output(self) -> None:
        head = "Traceback (most recent call last):\n  File \"/work/s.py\", line 9, in <module>\n    d = f(row['service_date'])\n"
        for error, want in (
            ("TypeError: strptime() argument 1 must be str, not int", True),  # the three of the second bus pilot
            ("IndexError: invalid index to scalar variable.", True),
            ("TypeError: strptime() argument 1 must be str, not numpy.int64", True),
            ("TypeError: 'int' object is not subscriptable", True),
            ("TypeError: 'numpy.int64' object is not subscriptable", True),
            ("TypeError: fromisoformat: argument must be str", True),
            ("AttributeError: 'float' object has no attribute 'split'", True),
            ("AttributeError: Can only use .str accessor with string values!", True),
            ("ValueError: time data '2033-03-27' does not match format '%Y%m%d'", True),
            ("ValueError: invalid literal for int() with base 10: '2033-03-27'", True),
            ("pandas.errors.ParserError: Error tokenizing data. C error: Expected 9 fields in line 3, saw 11", True),
            ("UnicodeDecodeError: 'utf-8' codec can't decode byte 0xff in position 0: invalid start byte", True),
            ("KeyError: 'date'", True),  # no later command works
            ("IndexError: list index out of range", True),
            # Mistakes that have nothing to do with the table; both occurred in the pilots.
            ("TypeError: int() takes at most 2 arguments (3 given)", False),
            ("TypeError: Cannot compare tz-naive and tz-aware datetime-like objects.", False),
            ("TypeError: 'NoneType' object is not subscriptable", False),
        ):
            d = self.base / hashlib.sha256(error.encode()).hexdigest()[:8]
            write_attempt(d, [GTFS_CALL, ("python3 s.py", 1, head + error)])
            call = {"command_matched": True, "tool_process_ok": True}
            self.assertEqual(tr.shallow_format_errors(d, "S", call)["output_parse_error"], want, error)
            self.assertFalse(tr.shallow_format_errors(d, "N", call)["output_parse_error"], error)

    def test_errors_that_do_not_speak_against_the_shallow_output(self) -> None:
        head = "Traceback (most recent call last):\n  File \"/work/s.py\", line 9, in <module>\n    t = f(row['gtfs_time'])\n"
        chain = "KeyError: 'time'\n\nThe above exception was the direct cause of the following exception:\n\n"
        works, fails, other = ("python3 s.py", 0, "ok"), ("cd /work && python3 s.py", 1, head + "KeyError: 'time'"), ("ls /work", 0, "s.csv")
        late = "ValueError: time data '24:35:00' does not match format '%H:%M:%S'"
        call = {"command_matched": True, "tool_process_ok": True}
        for i, (events, want) in enumerate([
            # GTFS counts on after midnight: a function that knows 0 to 23 h fails, whatever follows.
            ([("python3 s.py", 1, head + late)], (False, True, False)),
            ([("python3 s.py", 1, head + late.replace("24:35:00", "2033-03-27 25:01:00"))], (False, True, False)),
            ([("python3 s.py", 1, head + 'ValueError: time data "24:35:00" doesn\'t match format "%H:%M:%S", at position 7.')], (False, True, False)),
            ([("python3 s.py", 1, head + "ValueError: hour must be in 0..23")], (False, True, False)),
            ([("python3 s.py", 1, head + "pandas._libs.tslibs.parsing.DateParseError: hour must be in 0..23: 2033-03-27 24:35:00, at position 0")],
             (False, True, False)),
            ([("python3 s.py", 1, head + "ValueError: Invalid isoformat string: '2033-03-27T24:35:00'")], (False, True, False)),
            # The same message about a time or a date that every such function knows is a badly read table.
            ([("python3 s.py", 1, head + late.replace("24:35:00", "23:35:00"))], (True, False, False)),
            ([("python3 s.py", 1, head + "ValueError: time data '20330327' does not match format '%Y-%m-%d'")], (True, False, False)),
            # A wrong column name is mended once a later Python command works. A command without Python shows nothing.
            ([fails, works], (False, False, True)),
            ([fails, other], (True, False, False)),
            ([works, fails], (True, False, False)),
            ([("python3 s.py", 1, head + chain + "KeyError: 'time'"), fails, works], (False, False, True)),
            ([fails, ("python3 s.py | tail", 0, head + "KeyError: 'x'")], (True, False, False)),
            # Each error counts by itself, and errors of format count even if mended.
            ([fails, ("python3 s.py", 1, head + late), works], (False, True, True)),
            ([("python3 s.py", 1, head + "TypeError: strptime() argument 1 must be str, not int"), works], (True, False, False)),
        ]):
            d = self.base / f"kinds{i}"
            write_attempt(d, [GTFS_CALL, *events])
            got = tr.shallow_format_errors(d, "S", call)
            self.assertEqual(tuple(got.values()), (False, *want), events)
            self.assertEqual(tuple(got), tr.SHALLOW_ERRORS)

    def test_errors_of_code_that_a_traceback_does_not_quote(self) -> None:
        body = "import csv\nn = [(1, 2, 3)]\nfor a, b in n:\n    pass\nd = int(row['service_date'])\n"
        call = {"command_matched": True, "tool_process_ok": True}
        for i, (command, name) in enumerate([(f"cd /work && python3 - <<'EOF'\n{body}EOF\n", "stdin"), (f'python3 -c "{body}"', "string")]):
            # Line 5 reads a column of the tool's table; line 3 takes apart a list that the script made itself.
            for line, error, want in ((5, "ValueError: invalid literal for int() with base 10: '2033-03-27'", True),
                                      (3, "ValueError: too many values to unpack (expected 2)", False)):
                out = f'Traceback (most recent call last):\n  File "<{name}>", line {line}, in <module>\n{error}\n'
                d = self.base / f"inline{i}{line}"
                write_attempt(d, [GTFS_CALL, (command, 1, out)])
                self.assertEqual(tr.shallow_format_errors(d, "S", call)["output_parse_error"], want, (name, line))

    def test_reason_of_a_repeat_after_a_sandbox_failure(self) -> None:
        # as logged in the second bus pilot: the runner writes a sandbox failure as a transport error with 0 turns
        end = {"termination": "transport_error", "llm_turns": 0, "error_elapsed_s": None, "error": "TimeoutExpired: Command 'podman exec'"}
        self.assertEqual(an._repeat_reason({**end, "last_reply_s": 3.97}), "infra_error")
        self.assertEqual(an._repeat_reason({**end, "last_reply_s": None}), "infra_error before the first reply")
        lost = {**end, "error_elapsed_s": 300.0, "error": "ReadTimeout"}
        self.assertEqual(an._repeat_reason({**lost, "last_reply_s": None}), "transport_error before the first reply")
        self.assertEqual(an._repeat_reason({**lost, "llm_turns": 4, "last_reply_s": 12.0}), "transport_error")

    def test_history_of_the_attempts(self) -> None:
        path = self.base / "attempts.jsonl"
        end = {"event": "end", "run": "S/deep/c", "settled": False, "llm_turns": 4}
        rows = [{"event": "start", "run": "S/deep/c", "attempt_number": 1, "started_at": "2027-01-01T00:00:00.000+00:00"},
                {"event": "start", "run": "S/deep/c", "attempt_number": 2, "started_at": "2027-01-02T00:00:00.000+00:00"},
                {**end, "attempt_number": 2, "termination": "api_error", "error": "HTTP 503 API error: busy"},
                {"event": "start", "run": "S/deep/c", "attempt_number": 3, "started_at": "x"},
                {**end, "attempt_number": 3, "termination": "context_overflow", "error": "HTTP 400 context overflow: x", "llm_turns": 0},
                {"event": "start", "run": "S/deep/c", "attempt_number": 4, "started_at": "x"},
                {**end, "attempt_number": 4, "termination": "max_steps", "error": None, "settled": True}]
        path.write_text("".join(json.dumps(r) + "\n" for r in rows))
        self.assertEqual(an.attempt_history(path), {"S/deep/c": {
            "first_started_at": "2027-01-01T00:00:00.000+00:00",
            "repeat_reasons": ["cut off", "api_error HTTP 503", "context_overflow HTTP 400 before the first reply"]}})


class TestReportsFromFiles(unittest.TestCase):
    """Pilot and formal report on made-up pools and runs below a temporary folder."""

    RELEASE = {"id": 7, "url": "u", "published_at": "2026-12-20T00:00:00Z", "freeze_manifest_sha256": "0" * 64, "commit": "c" * 40}

    TRUTH, WRONG = {"T1": 100.0, "T2": 200.0}, {"T1": 100.0, "T2": 300.0}

    def setUp(self) -> None:
        self._td = tempfile.TemporaryDirectory()
        self.addCleanup(self._td.cleanup)
        self.base = Path(self._td.name)
        tag = mock.patch.object(an, "tag_commit", return_value=self.RELEASE["commit"])
        tag.start()
        self.addCleanup(tag.stop)

    def _pool(self, mode: str) -> tuple[Path, Path, list[dict]]:
        inst, runs = self.base / "inst", self.base / "runs"
        window = ["20290325", TestTrajectoryReading.T0.isoformat(), TestTrajectoryReading.T1.isoformat(), 3, "spring"]
        instances = [{**c, "city": "vienna", "dst_kind": "spring", "service_date": "20290325", "window": window} for c in gen.planned_cases(mode)]
        for c in instances:
            hidden = inst / c["case"] / "hidden"
            hidden.mkdir(parents=True)
            (inst / c["case"] / "input").mkdir()
            (inst / c["case"] / "input/prompt.md").write_text(c["case"])
            trap = tr.N_KEY_TRAP if c["rq2_family"] == "N" else tr.S_KEY_TRAP
            (hidden / "truth.json").write_text(json.dumps({"tolerance": {"type": "abs", "value": 1.0}, "answer": self.TRUTH}))
            (hidden / "audit.json").write_text(json.dumps({"variants": {trap: {"values": self.WRONG}}}))
            (hidden / transit.LOCAL_CLOCK_FILE).write_text(json.dumps({"values": self.WRONG}))
            c["files"] = gate.item_files(inst / c["case"])
        (inst / "manifest.json").write_text(json.dumps({"mode": f"v3_depth_{mode}", "instances": instances, "pairs": []}))
        return inst, runs, instances

    READ = "t = [r['epoch_utc'] for r in csv.DictReader(open('/work/departures.csv'))]\n"
    READ_N = "t = list(csv.DictReader(open('/work/turn_graph.csv')))\n"

    def _pilot(self) -> tuple[Path, Path, list[dict]]:
        """A pilot that meets every requirement: tool called, deep columns read, no format error."""
        inst, runs, instances = self._pool("pilot")
        jobs = an.expected_jobs({"instances": instances}, "pilot")
        for i, j in enumerate(jobs):
            call, src = (GTFS_CALL, self.READ) if j["family"] == "S" else (OSM_CALL, self.READ_N)
            write_attempt(an._attempt_dir(runs, j), [call, ("python3 s.py", 0, "")], scripts={"s.py": src}, answer={"T": 1},
                          seconds=100.0, started_at=1000.0 + i % 16, finished_at=1100.0 + i % 16)
        write_attempts_log(runs, jobs)
        return inst, runs, jobs

    def _requirements(self, inst: Path, runs: Path) -> dict[str, tuple]:
        rep = an.pilot_report(inst, runs)
        self.assertEqual(rep["all_requirements_met"], all(r["met"] for r in rep["requirements"]))
        return {r["item"]: (r["value"], r["of"], r["met"]) for r in rep["requirements"]}

    def test_pilot_report_is_blind(self) -> None:
        inst, runs, _ = self._pilot()
        real_read = Path.read_text

        def guarded(self: Path, *a, **k):
            assert "hidden" not in self.parts and self.name != "answer.json", self
            return real_read(self, *a, **k)

        with mock.patch.object(Path, "read_text", guarded):
            rep = an.pilot_report(inst, runs)
        self.assertEqual((rep["n_runs"], rep["n_expected"], rep["all_requirements_met"], rep["runs_to_repeat"]), (64, 64, True, []))
        self.assertAlmostEqual(rep["cu"]["cu_total"]["qwen4"], 115 / 3600 * an.CU_PER_HOUR)
        self.assertEqual(rep["cu"]["idle_gaps_removed_minutes"], {"qwen4": [], "gemma4": []})
        self.assertNotRegex(json.dumps(rep), r"pass|truth|label|correct|通过率|答对")
        self.assertEqual(rep["deep_tool_completed"], {f: {"k": 16, "n": 16, "rate": 1.0} for f in ("N", "S")})

    def test_pilot_requirements(self) -> None:
        inst, runs, jobs = self._pilot()
        want = {f"{item}/{f}{arm}": (n, 16, True) for f in ("N", "S") for item, arm, n in (
            ("tool_called", "/shallow", 16), ("tool_called", "/deep", 16), ("deep_output_read", "", 16), ("shallow_output_parse_error", "", 0))}
        want["runs_without_a_result"] = (0, 64, True)
        self.assertEqual(self._requirements(inst, runs), want)
        deep, shallow = ([j for j in jobs if (j["family"], j["arm"]) == ("S", a)] for a in ("deep", "shallow"))

        def change(j: dict, events: list, src: str = self.READ, **kw) -> None:
            write_attempt(an._attempt_dir(runs, j), events, scripts={"s.py": src}, seconds=100.0, **kw)

        run = ("python3 s.py", 0, "")
        # One run without a tool call is allowed, and it leaves the denominator of the reading rate.
        change(deep[0], [run], "x = 1\n")
        self.assertEqual(self._requirements(inst, runs), {**want, "tool_called/S/deep": (15, 16, True), "deep_output_read/S": (15, 15, True)})
        change(deep[1], [run], "x = 1\n")
        self.assertEqual(self._requirements(inst, runs)["tool_called/S/deep"], (14, 16, False))
        # 90 % of 16 is 14.4. A column chosen by a variable counts as not read and is shown separately.
        # A call that fails counts as called and not as completed; there is no output to read then.
        change(deep[1], [(GTFS_CALL[0], 1, "error"), run], "x = 1\n")
        self.assertEqual(self._requirements(inst, runs)["tool_called/S/deep"], (15, 16, True))
        self.assertEqual(an.pilot_report(inst, runs)["deep_tool_completed"]["S"], {"k": 14, "n": 16, "rate": 14 / 16})
        dynamic = "import pandas as pd\nx = pd.read_csv('/work/stop_events.csv').iloc[:, 5]\n"
        change(deep[0], [GTFS_CALL, run])
        change(deep[1], [GTFS_CALL, run], dynamic)
        self.assertEqual(self._requirements(inst, runs)["deep_output_read/S"], (15, 16, True))
        change(deep[0], [GTFS_CALL, run], dynamic)
        self.assertEqual(self._requirements(inst, runs)["deep_output_read/S"], (14, 16, False))
        line = next(r for r in an.pilot_report(inst, runs)["requirements"] if r["item"] == "deep_output_read/S")
        self.assertEqual(line["of_which_undetermined"], 2)
        # One parse error of the shallow output, or one run without a result, is one too many.
        change(shallow[0], [GTFS_CALL, ("python3 s.py", 1, "Traceback (most recent call last)\n  d = r['gtfs_time']\nKeyError: 'gtfs_time'")])
        change(shallow[1], [GTFS_CALL], termination="transport_error")
        got = self._requirements(inst, runs)
        self.assertEqual((got["shallow_output_parse_error/S"], got["runs_without_a_result"]), ((1, 16, False), (1, 64, False)))
        line = next(r for r in an.pilot_report(inst, runs)["requirements"] if r["item"] == "shallow_output_parse_error/S")
        self.assertEqual(line["not_counted"], {"late_hour_error": 0, "mended_lookup_error": 0})
        # The same error counts no longer once a later command works; it is still reported.
        wrong = ("python3 s.py", 1, "Traceback (most recent call last)\n  d = r['gtfs_time']\nKeyError: 'gtfs_time'")
        change(shallow[0], [GTFS_CALL, wrong, run])
        line = next(r for r in an.pilot_report(inst, runs)["requirements"] if r["item"] == "shallow_output_parse_error/S")
        self.assertEqual((line["value"], line["met"], line["not_counted"]), (0, True, {"late_hour_error": 0, "mended_lookup_error": 1}))
        # The road half is judged on its own.
        self.assertEqual({k: v for k, v in got.items() if "/N" in k}, {k: v for k, v in want.items() if "/N" in k})
        (an._attempt_dir(runs, shallow[2]) / "result.json").unlink()
        self.assertEqual(self._requirements(inst, runs)["runs_without_a_result"], (2, 64, False))

    def test_pilot_cost(self) -> None:
        # Runs overlap; the pauses are 600 s (kept) and 601 s (removed), whatever the order of the list.
        spans = [(1000.0, 1300.0), (1100.0, 1200.0), (1900.0, 2000.0), (2601.0, 2700.0)]
        self.assertEqual(an.busy_seconds(spans[::-1]), (1700.0 - 601.0, [601.0]))
        self.assertEqual(an.busy_seconds(spans[:1]), (300.0, []))
        rows = [{"profile": m, "family": f, "arm": a, "seconds": s + 10 * (f == "N")} for m in an.MODELS for f in ("N", "S")
                for a, s in (("shallow", 200.0), ("shallow", 300.0), ("deep", 100.0))]
        got = an.formal_cost_estimate({"qwen4": 6.0, "gemma4": 12.0}, rows)
        seconds, per_second = 64 * (260 + 110) + 64 * (250 + 100) + 32 * 250, 6.0 / 1230
        self.assertAlmostEqual(got["qwen4"]["cu_per_run_second"], per_second)
        self.assertAlmostEqual(got["qwen4"]["cu"], per_second * seconds)
        self.assertAlmostEqual(got["cu_total"], 3 * per_second * seconds)
        self.assertEqual(sum(an.FORMAL_RUNS_PER_MODEL.values()), 288)
        self.assertIsNone(an.formal_cost_estimate({"qwen4": 6.0}, rows)["cu_total"])
        self.assertIsNone(an.formal_cost_estimate({"qwen4": 6.0}, rows[:2])["cu_total"])

    def test_results_have_to_fit_the_record_of_the_attempts(self) -> None:
        inst, runs, jobs = self._pilot()
        log = runs / "qwen4/attempts.jsonl"
        good = log.read_text()
        name = f"qwen4/{jobs[0]['family']}/{jobs[0]['arm']}/{jobs[0]['case']}"
        log.write_text("".join(good.splitlines(keepends=True)[2:]))  # the first run was never recorded
        with self.assertRaisesRegex(SystemExit, f"do not fit attempts.jsonl:\n{name}$"):
            an.pilot_report(inst, runs)
        # A later attempt that was cut off: the result in the folder no longer counts.
        log.write_text(good + json.dumps({"event": "start", "run": name.removeprefix("qwen4/"), "attempt_number": 2, "started_at": "x"}) + "\n")
        self.assertEqual(an.pilot_report(inst, runs)["runs_to_repeat"], [f"{name} (cut_off)"])

    def _write_configs(self, inst: Path, runs: Path, **change) -> None:
        gate.write_generation_receipt(inst, self.RELEASE)
        gate.write_blind_check_receipt(inst, {"pairs": 64})
        for m in an.MODELS:
            cfg = {"mode": "v3_depth_formal_unscored", "profile": m, "instances_manifest_file_sha256": gate.sha256_of(inst / "manifest.json"),
                   "n_jobs": 288, "model_override": None, "api_base_url": "http://127.0.0.1:18000/v1/chat/completions",
                   "release": self.RELEASE, **gate.require_receipts(inst, self.RELEASE),
                   "provenance": {"file_sha256": rn.collect_provenance()["file_sha256"]}}
            (runs / m).mkdir(parents=True, exist_ok=True)
            (runs / m / "config.json").write_text(json.dumps({**cfg, **(change if m == "gemma4" else {})}))
            self._write_logs(runs / m)

    def _write_logs(self, folder: Path, *, started: str = "2026-12-20T00:00:01.000+00:00", heads: tuple[str, ...] = ("c" * 40,)) -> None:
        """launches.jsonl, and attempts.jsonl where the test has none of its own."""
        (folder / "launches.jsonl").write_text("".join(json.dumps({"launch_id": f"l{i}", "git_head": h}) + "\n" for i, h in enumerate(heads)))
        if not (folder / "attempts.jsonl").exists():
            rows = [{"event": "start", "run": "N/deep/a", "attempt_number": 1, "started_at": t}
                    for t in ("2027-01-01T05:00:00.000+00:00", started)]
            (folder / "attempts.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))

    def test_formal_report_refuses_before_opening_hidden(self) -> None:
        inst, runs, instances = self._pool("formal")
        job = an.expected_jobs({"instances": instances}, "formal")[0]
        write_attempt(an._attempt_dir(runs, job), [OSM_CALL])
        write_attempts_log(runs, [job])
        with mock.patch.object(an, "score_attempt", side_effect=AssertionError("hidden opened")):
            with mock.patch.object(an, "assert_v3_depth_prereg_ready", side_effect=SystemExit("REFUSED: no tag")) as ready:
                with self.assertRaisesRegex(SystemExit, "no tag"):
                    an.formal_report(inst, runs)
            ready.assert_called_once_with(True)
            with mock.patch.object(an, "assert_v3_depth_prereg_ready"):
                with self.assertRaisesRegex(SystemExit, "gemma4: config.json is missing"):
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
        self.assertEqual((got["tag"], got["release"]), ("prereg-v3-depth", self.RELEASE))
        self.assertEqual(got["instances_manifest_file_sha256"], gate.sha256_of(inst / "manifest.json"))
        self.assertEqual({got[k]["pool_manifest_sha256"] for k in ("generation_receipt", "blind_check_receipt")},
                         {got["instances_manifest_file_sha256"]})
        self.assertEqual(got["config_sha256"], {m: gate.sha256_of(runs / m / "config.json") for m in an.MODELS})
        self.assertRegex(got["git_head"], r"^[0-9a-f]{40}$")
        self.assertEqual(got["tag_commit"], self.RELEASE["commit"])
        self.assertEqual({k: v for k, v in got["first_after_release"].items() if k != "items generated"},
                         {f"{m}: first run started": "2026-12-20T00:00:01.000+00:00" for m in an.MODELS})
        files = rn.collect_provenance()["file_sha256"]
        for change, why in [
            ({"mode": "v3_depth_pilot_unscored"}, "mode"), ({"profile": "qwen4"}, "profile"),
            ({"instances_manifest_file_sha256": "0" * 64}, "manifest"), ({"n_jobs": 32}, "n_jobs"),
            ({"model_override": "other"}, "model_override"), ({"provenance": {}}, "eval_kernel.py"),
            ({"api_base_url": "http://127.0.0.1.example.org/v1/chat/completions"}, "not a local address"),
            ({"api_base_url": None}, "not a local address"),
            ({"provenance": {"file_sha256": {**files, "policy.py": "0"}}}, "gemma4: ran with a different policy.py"),
            ({"release": None}, "gemma4: config.json has no release"),
            ({"release": {**self.RELEASE, "id": 8}}, "gemma4: another release"),
            ({"blind_check_receipt": {"passed": True}}, "gemma4: another blind_check_receipt"),
        ]:
            self._write_configs(inst, runs, **change)
            with self.assertRaisesRegex(SystemExit, why) as cm:
                an.check_run_provenance(inst, runs)
            self.assertNotIn("qwen4:", str(cm.exception))
        self._write_configs(inst, runs)
        # What the runs left on disk is held against the tag and the time of the Release once more.
        with mock.patch.object(an, "tag_commit", return_value="d" * 40):
            with self.assertRaisesRegex(SystemExit, "Release is of commit cccccccccccc, but tag prereg-v3-depth points to dddddddddddd"):
                an.check_run_provenance(inst, runs)
        (runs / "gemma4/attempts.jsonl").unlink()
        for at in ("2026-12-20T00:00:00.000+00:00", "2026-12-19T23:59:59.000+00:00", "2026-12-20T07:59:00.000+08:00"):
            self._write_logs(runs / "gemma4", started=at)
            with self.assertRaisesRegex(SystemExit, "gemma4: first run started at .*, not after the Release") as cm:
                an.check_run_provenance(inst, runs)
            self.assertNotIn("qwen4:", str(cm.exception))
            (runs / "gemma4/attempts.jsonl").unlink()
        self._write_logs(runs / "gemma4", heads=("c" * 40, "e" * 40))
        with self.assertRaisesRegex(SystemExit, "gemma4: launch l1 ran commit eeeeeeeeeeee"):
            an.check_run_provenance(inst, runs)
        (runs / "gemma4/launches.jsonl").unlink()
        with self.assertRaisesRegex(SystemExit, "gemma4: attempts.jsonl or launches.jsonl records no start"):
            an.check_run_provenance(inst, runs)
        self._write_configs(inst, runs)
        receipt = json.loads((inst / gate.GENERATION_RECEIPT).read_text())
        (inst / gate.GENERATION_RECEIPT).write_text(json.dumps({**receipt, "generated_at": "2026-12-19T23:00:00+00:00"}))
        for m in an.MODELS:
            cfg = json.loads((runs / m / "config.json").read_text())
            (runs / m / "config.json").write_text(json.dumps({**cfg, **gate.require_receipts(inst, self.RELEASE)}))
        with self.assertRaisesRegex(SystemExit, "items generated at 2026-12-19T23:00:00.*, not after the Release"):
            an.check_run_provenance(inst, runs)
        self._write_configs(inst, runs)
        (inst / gate.BLIND_CHECK_RECEIPT).unlink()
        with self.assertRaisesRegex(SystemExit, "receipt of the blind check"):
            an.check_run_provenance(inst, runs)
        self.assertNotIn("--allow-partial", {o for a in an.build_arg_parser()._actions for o in a.option_strings})

    def _formal(self) -> tuple[Path, Path, list[dict]]:
        """576 answered runs: every deep answer is right, and on active items four of five shallow ones are wrong."""
        inst, runs, instances = self._pool("formal")
        self._write_configs(inst, runs)
        jobs = an.expected_jobs({"instances": instances}, "formal")
        for i, j in enumerate(jobs):
            ok = j["arm"] == "deep" or j["role"] == "twin" or i % 5 == 0
            write_attempt(an._attempt_dir(runs, j), [OSM_CALL if j["family"] == "N" else GTFS_CALL], answer=self.TRUTH if ok else self.WRONG)
        return inst, runs, jobs

    def test_formal_report_refuses_items_that_were_changed(self) -> None:
        inst, runs, jobs = self._formal()
        write_attempts_log(runs, jobs)
        case = jobs[0]["case"]
        d = inst / case
        prompt, truth = d / "input/prompt.md", d / "hidden/truth.json"
        with mock.patch.object(an, "assert_v3_depth_prereg_ready"):
            for path, text, why in [(prompt, "another question", "input/prompt.md is changed"),
                                    (truth, truth.read_text().replace("200.0", "300.0"), "hidden/truth.json is changed"),
                                    (d / "input/data.csv", "x", "input/data.csv is new"), (d / "hidden/more.json", "{}", "hidden/more.json is new"),
                                    (prompt, None, "input/prompt.md is missing"), (d / "hidden/audit.json", None, "hidden/audit.json is missing")]:
                before = path.read_bytes() if path.exists() else None
                path.unlink(missing_ok=True) if text is None else path.write_text(text)
                with mock.patch.object(an, "score_attempt", side_effect=AssertionError("scored")), \
                        self.assertRaisesRegex(SystemExit, f"REFUSED: 1 items are not those of manifest.json:\n{case}: {why}$"):
                    an.formal_report(inst, runs)
                path.unlink(missing_ok=True) if before is None else path.write_bytes(before)
            self.assertEqual(an.formal_report(inst, runs)[0]["n_records"], 576)

    def test_no_content_of_a_model_stops_the_unblinding(self) -> None:
        """Scripts and answers that break the readers: the report is finished, and the tests give the same numbers."""
        inst, runs, jobs = self._formal()
        write_attempts_log(runs, jobs)
        reader = TestTrajectoryReading
        long_sum = reader.HEAD + "x = " + " + ".join(["1"] * 20000) + "\no = x - x % 3600\nif t0.timestamp() <= x:\n    n = 1\n" + reader.TAIL
        nested = "[" * 200000 + "]" * 200000
        huge, digits = '{"T1": 100.0, "T2": 1' + "0" * 400 + "}", '{"T1": 100.0, "T2": ' + "9" * 5000 + "}"
        run = ("python3 s.py", 0, "")

        def rewrite(j: dict, src: str | None = None, raw: str | None = None) -> None:
            d = an._attempt_dir(runs, j)
            call = OSM_CALL if j["family"] == "N" else GTFS_CALL
            write_attempt(d, [call, run] if src else [call], scripts={"s.py": src} if src else None)
            if raw is not None:
                (d / "answer.json").write_text(raw)

        wrong = {f: [j for i, j in enumerate(jobs) if j["family"] == f and j["arm"] == "shallow" and j["role"] == "active" and i % 5] for f in an.FAMILIES}
        with mock.patch.object(an, "assert_v3_depth_prereg_ready"):
            before, _ = an.formal_report(inst, runs)
            self.assertEqual(before["unusable"], {"answers": {}, "steps": {}})
            for f in an.FAMILIES:
                # Code: on failed and on passed runs, in both arms. Answers: only where the run had failed anyway.
                for j in (wrong[f][0], next(j for j in jobs if j["family"] == f and j["arm"] == "deep")):
                    rewrite(j, src=long_sum)
                for j, raw in zip(wrong[f][1:], (nested, '{"T1": ' + nested + "}", huge, digits, '{"T1": 100.0, "T2": NaN}', '{"T1": 100.0, "T2": 1e999}')):
                    rewrite(j, raw=raw)
                rewrite(wrong[f][7], src=long_sum, raw=huge)
            after, records = an.formal_report(inst, runs)
        for k in ("tests", "conclusion", "conservative_check", "families"):
            self.assertEqual(json.dumps(after[k], sort_keys=True), json.dumps(before[k], sort_keys=True), k)
        for f in an.FAMILIES:
            self.assertEqual(after["unusable"]["answers"][f"{f}/shallow/active"],
                             {"not_parsed: RecursionError": 2, "number_not_finite": 4, "not_parsed: ValueError": 1})
            self.assertEqual(after["mechanism"]["failures"][f"{f}/shallow/active"]["n_failed"], before["mechanism"]["failures"][f"{f}/shallow/active"]["n_failed"])
        steps = after["unusable"]["steps"]
        self.assertTrue({"S/shallow/active", "S/deep/active"} <= steps.keys(), steps)
        self.assertEqual({k.split(": ")[1] for d in steps.values() for k in d}, {"RecursionError", "OverflowError"})
        for step in ("tool_call: RecursionError", "window_filter: RecursionError", "equivalent_origins: RecursionError", "matching_methods: OverflowError"):
            self.assertEqual(steps["S/shallow/active"].get(step), 2, (step, steps))
        self.assertEqual(after["mechanism"]["s_equivalent_origins"]["shallow/active"]["found"], {"undetermined": 2})
        text = an.render_text(after)
        for part in ("无法解析（RecursionError）", "无法解析（ValueError）", "含有无法转成有限数的数字", "时间窗（RecursionError）", "无法判定"):
            self.assertIn(part, text)
        self.assertNotRegex(text, r"None|\bnan\b|not_parsed|window_filter")
        json.dumps(records)

    def test_an_error_in_the_item_is_not_blamed_on_the_answer(self) -> None:
        truth = {"tolerance": {"type": "abs", "value": 1.0}, "answer": {"T1": 1.0}}
        self.assertEqual(an.score_parsed(truth, {"T1": 1.5}, None), (True, None))
        self.assertEqual(an.score_parsed(truth, {"T1": 10**400}, None), (False, "not_scored: OverflowError"))
        self.assertEqual(an.score_parsed(truth, [1.0], None), (False, None))
        with self.assertRaisesRegex(SystemExit, "does not pass its own check"):
            an.score_parsed({**truth, "answer": {"T1": float("nan")}}, {"T1": 1.0}, None)

    def test_formal_report_end_to_end(self) -> None:
        inst, runs, jobs = self._formal()
        truth = self.TRUTH
        broken = next(j for j in jobs if j["arm"] == "deep")
        lost = {"event": "start", "attempt_number": 1, "started_at": "2026-12-31T00:00:00.000+00:00"}
        write_attempts_log(runs, jobs, **{broken["case"]: [lost]})
        for j in jobs:
            if j["case"] == broken["case"]:
                f = an._attempt_dir(runs, j) / "result.json"
                f.write_text(json.dumps({**json.loads(f.read_text()), "attempt_number": 2}))
        rejected = {"error": rn.HTTP_400_ERROR + " bad request", "llm_turns": 3, "launch_id": "a"}
        with mock.patch.object(an, "assert_v3_depth_prereg_ready"):
            for term, cause in (("api_error", {**rejected, "error": "API error: model not found", "llm_turns": 0}),
                                ("api_error", {**rejected, "llm_turns": 0}),
                                ("context_overflow", {**rejected, "error": "HTTP 400 context overflow: x", "llm_turns": 0})):
                write_attempt(an._attempt_dir(runs, broken), [OSM_CALL], answer=truth, termination=term, attempt_errors=[cause] * 3,
                              llm_turns=0, attempt_number=2)
                with mock.patch.object(an, "score_attempt", side_effect=AssertionError("hidden opened")):
                    with self.assertRaisesRegex(SystemExit, f"1 runs have no result.*\n.*{broken['case']} \\({term}\\)"):
                        an.formal_report(inst, runs)
            write_attempt(an._attempt_dir(runs, broken), [OSM_CALL], answer=truth, termination="api_error",
                          attempt_errors=[rejected] * 3, attempt_number=2)
            rep, records = an.formal_report(inst, runs)
        self.assertEqual((rep["n_records"], rep["partial_unit_test_only"]), (576, False))
        self.assertEqual(rep["provenance"], an.check_run_provenance(inst, runs))
        failed = [r for r in records if r["arm"] == "deep" and not an.strict_pass(r)]
        self.assertEqual([(r["case"], r["failure"]["end"]) for r in failed], [(broken["case"], "rejected_requests")])
        fams = rep["families"]
        self.assertEqual(sum(v["k"] for f in an.FAMILIES for k, v in fams[f]["pass_rate"].items() if k.endswith("/deep")), 255)
        self.assertEqual(sum(sum(v.values()) for v in fams[broken["family"]]["failed_runs_by_end"].values() if "rejected_requests" in v), 1)
        self.assertEqual(rep["repeated_runs"][f"{broken['family']}/deep/{broken['profile']}"]["reasons"], {"cut off": 1})
        self.assertEqual(rep["time_blocks"][0]["first_start"], "2026-12-31T00:00:00+00:00")
        shallow = rep["mechanism"]["failures"]["S/shallow/active"]
        self.assertEqual(shallow["matching_methods"], {"local_clock": shallow["n_failed"], tr.S_KEY_TRAP: shallow["n_failed"]})
        self.assertEqual(shallow["combinations"], {f"local_clock + {tr.S_KEY_TRAP}": shallow["n_with_several_hits"]})
        self.assertEqual(set(rep["mechanism"]["s_window_filter"]["deep/twin"]), {"target_day", "previous_day"})
        text = an.render_text(rep)
        self.assertIn("钟面相加 ＋ 零点转 UTC", text)
        self.assertNotRegex(text, r"None|\bnan\b|trap_midnight_plus_offset [\d]")

    def test_score_attempt(self) -> None:
        inst, runs = self.base / "inst", self.base / "runs"
        truth = {f"T{i}": 100.0 * i for i in range(1, 6)}
        ignore = {**truth, "T5": 420.0}
        hidden = inst / "c1" / "hidden"
        hidden.mkdir(parents=True)
        (hidden / "truth.json").write_text(json.dumps({"tolerance": {"type": "abs", "value": 15.0}, "answer": truth}))
        (hidden / "audit.json").write_text(json.dumps({"variants": {tr.N_KEY_TRAP: {"values": ignore}}}))
        job = {"profile": "qwen4", "family": "N", "arm": "shallow", "case": "c1", "pair_id": "N001", "role": "active",
               "city": "vienna", "dst_kind": None, "service_date": None, "utc_window": None}
        src = "import csv\nR = list(csv.DictReader(open('/work/g/restrictions_parsed.csv')))\n"
        res = {"termination": "final", "llm_turns": 3, "last_reply_s": 12.5, "attempt_number": 1}
        adir = runs / "qwen4/N/shallow/c1"
        for answer, passed, category in ((truth, True, None), (ignore, False, "ignored_restrictions"),
                                         ({**truth, "T5": 460.0}, False, "attempted_turn_logic_error")):
            write_attempt(adir, [OSM_CALL, ("python3 s.py", 0, "")], scripts={"s.py": src}, answer=answer)
            rec = an.score_attempt(inst, runs, job, res)
            self.assertEqual((rec["pass"], (rec["failure"] or {}).get("category"), rec["tool_called"]), (passed, category, True))
            self.assertEqual((rec["last_reply_s"], rec["attempt_number"]), (12.5, 1))
        for raw, state in (("{'T1': 1}", "malformed"), ("null", "malformed"), ("[1]", "malformed"), ('{"T1": 1}', "key_mismatch"), (None, "absent")):
            (adir / "answer.json").unlink(missing_ok=True)
            if raw is not None:
                (adir / "answer.json").write_text(raw)
            rec = an.score_attempt(inst, runs, job, res)
            self.assertEqual((rec["pass"], rec["failure"]["answer_file"], rec["failure"]["end"]), (False, state, "submitted"), raw)

    def test_score_attempt_reads_the_sealed_local_clock_answer(self) -> None:
        inst, runs = self.base / "inst", self.base / "runs"
        hidden = inst / "s1" / "hidden"
        hidden.mkdir(parents=True)
        truth, clock = {"HUB_01": 19, "HUB_02": 20}, {"HUB_01": 22, "HUB_02": 23}
        (hidden / "truth.json").write_text(json.dumps({"tolerance": {"type": "abs", "value": 0.1}, "answer": truth}))
        (hidden / "audit.json").write_text(json.dumps({"variants": {tr.S_KEY_TRAP: {"values": {"HUB_01": 16, "HUB_02": 15}}}}))
        (hidden / transit.LOCAL_CLOCK_FILE).write_text(json.dumps({"values": clock}))
        job = {"profile": "qwen4", "family": "S", "arm": "shallow", "case": "s1", "pair_id": "S001", "role": "active", "city": "vienna",
               "dst_kind": "spring", "service_date": "20290325",
               "utc_window": [TestTrajectoryReading.T0.isoformat(), TestTrajectoryReading.T1.isoformat()]}
        write_attempt(runs / "qwen4/S/shallow/s1", [GTFS_CALL, ("python3 s.py", 0, "")],
                      scripts={"s.py": "t = datetime.combine(d, time(0), tzinfo=ZoneInfo(tz)) + timedelta(seconds=s)\n"}, answer=clock)
        rec = an.score_attempt(inst, runs, job, {"termination": "final", "llm_turns": 3})
        self.assertEqual((rec["failure"]["category"], rec["failure"]["matching_methods"]), ("local_clock", ["local_clock"]))
        self.assertEqual((rec["window_filter"], rec["equivalent_origins"]), ({"target_day": "undetermined", "previous_day": "undetermined"}, []))


if __name__ == "__main__":
    unittest.main(verbosity=1)

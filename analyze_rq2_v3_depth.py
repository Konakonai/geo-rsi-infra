#!/usr/bin/env python3
"""Tool-depth study: scoring, gated tests, sensitivity checks, descriptive records and conclusion table.

Primary outcome: strict in-budget pass (`scripts/audit_review_remediation.py::_pass_under_convention`
with `strict_itt=True`). For pair i, averaged over the two models:
    d_act  = deep - shallow on the active instance
    d_twin = deep - shallow on the twin instance
    DiD    = d_act - d_twin
Fixed-order gate (one-sided, total FWER <= 0.025):
    H1  pooled d_act > 0   (Welch t, two families weighted equally)
    H2  pooled DiD   > 0   (only if H1 passes)
    H3  DiD > 0 in N and in S (t with n-1 df each, Holm 0.0125 / 0.025, only if H2 passes)
A test with a standard error of zero has no p value and no interval, and counts as not passed.
The extra arm `shallow_clear` never enters H1-H3. Everything else in the report is descriptive or a
sensitivity check and changes no decision.

`--mode pilot` reports invocation, output use, format errors and cost only, never an outcome.
`--mode formal` first repeats the tag check of the runner and matches both `config.json` files against
the frozen files and the instance pool. It opens no hidden file until all 576 runs exist and none of
them still has to be repeated because of a transport or API error. Before the first run is scored, every file of
every item has to be the one that the generator recorded.

No answer and no script of a model can stop the unblinding. An answer that cannot be parsed, or that holds a number
beyond any finite `float`, counts as not passed and is counted on its own. A descriptive step that raises an error
is reported as undetermined with the kind of error; the tests use none of these steps.
Only the Python standard library is used for the statistics.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import re
import sys
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Iterable

REPO_ROOT = Path(__file__).resolve().parent
for _p in (REPO_ROOT, REPO_ROOT / "scripts"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import analyze_rq2_v3_depth_traces as tr  # noqa: E402
from analyze_rq2_v3_depth_text import render_text  # noqa: E402
import audit_invocation_v2 as inv  # noqa: E402
import run_rq2_v3_depth as rn  # noqa: E402
from audit_review_remediation import (  # noqa: E402
    _pass_under_convention,
    _percentile,
    _student_t_two_tail_p,
    _t_crit_95,
)
from benchmarks.score import score_answer  # noqa: E402
from benchmarks.v3_depth_gate import (  # noqa: E402
    FROZEN_PATHS,
    TAG_NAME,
    assert_v3_depth_prereg_ready,
    require_item_files,
    require_receipts,
    tag_commit,
)

# Only for the wording about the pooled difference in differences (H2); it changes no test.
SESOI = 0.15
ALPHA_ONE_SIDED = 0.025
HOLM_LEVELS = (0.0125, 0.025)
PAIRS_PER_FAMILY = 32
EXPECTED_FORMAL_RECORDS = 576
MODELS: tuple[str, ...] = ("qwen4", "gemma4")
FAMILIES: tuple[str, ...] = ("N", "S")
ROLES: tuple[str, ...] = ("active", "twin")
PRIMARY_ARMS: tuple[str, ...] = ("shallow", "deep")
EXTRA_ARM = "shallow_clear"
TESTS = ("H1", "H2", "H3_N", "H3_S")
BOOTSTRAP_B = 10000
BOOTSTRAP_SEED = 20261224
# Bounded-mean check: bets as fractions of the largest admissible one, averaged with equal weight.
BET_FRACTIONS = (0.25, 0.50, 0.75, 0.95)
DIFFERENCES = (-1.0, -0.5, 0.0, 0.5, 1.0)
TIME_BLOCKS = 4
# Observed on one Colab G4 machine: 86.69 CU in 7 h 01 min (prereg/DEVIATIONS.md, section 7.23).
CU_PER_HOUR = 86.69 / (7 + 1 / 60)
# Pilot cost: a longer pause between two runs means the machine was not in use for the study.
IDLE_GAP_S = 600.0
# Requirements of the pilot: 16 runs per family and tool.
PILOT_RUNS_PER_TOOL = 16
PILOT_MIN_CALLED = 15
PILOT_MIN_READ = 0.90
# Formal runs of one model, for the cost estimate.
FORMAL_RUNS_PER_MODEL = {("N", "shallow"): 64, ("N", "deep"): 64, ("S", "shallow"): 64, ("S", "deep"): 64, ("S", EXTRA_ARM): 32}

# Earlier spring instances of these cities could be solved with plain local clock arithmetic.
SPRING_LOOPHOLE_CITIES = frozenset({"vienna", "berlin", "melbourne"})
S_METHOD_NOTE = (
    "全部起作用题上都能从答案区分“钟面相加”（local_clock）和“零点转 UTC”（trap_midnight_plus_offset）；"
    "但“零点转 UTC”和“当地正午减 12 小时”（pep495_local_sub12）答案相同，只能看代码"
)


# ---------------------------------------------------------------------------
# Statistics
# ---------------------------------------------------------------------------
def _mean(xs: list[float]) -> float:
    return sum(xs) / len(xs)


def _var(xs: list[float]) -> float:
    m = _mean(xs)
    return sum((x - m) ** 2 for x in xs) / (len(xs) - 1)


def _t_summary(estimate: float, se: float, df: float | None, **extra: Any) -> dict[str, Any]:
    """t statistic, one-sided p (upper tail) and two-sided 95% CI; with a zero SE there is neither p nor CI."""
    out: dict[str, Any] = {"estimate": estimate, "se": se, "df": df, **extra}
    if se <= 1e-15 or df is None:
        return {**out, "se": 0.0, "t": None, "p_one_sided": None, "ci95": None, "flag": "zero_standard_error"}
    t = estimate / se
    two = _student_t_two_tail_p(t, df)
    half = _t_crit_95(df) * se
    return {**out, "t": t, "p_one_sided": two / 2 if t > 0 else 1 - two / 2,
            "ci95": [estimate - half, estimate + half], "flag": None}


def one_sample_t(d: list[float]) -> dict[str, Any]:
    if len(d) < 2:
        raise ValueError("one_sample_t needs at least two pairs")
    return _t_summary(_mean(d), math.sqrt(_var(d) / len(d)), float(len(d) - 1), n=len(d))


def welch_two_family_test(d_n: list[float], d_s: list[float]) -> dict[str, Any]:
    """Equal-weight mean of two family means with Welch-Satterthwaite degrees of freedom."""
    if len(d_n) < 2 or len(d_s) < 2:
        raise ValueError("welch_two_family_test needs at least two pairs per family")
    v_n, v_s = _var(d_n) / len(d_n), _var(d_s) / len(d_s)
    denom = v_n**2 / (len(d_n) - 1) + v_s**2 / (len(d_s) - 1)
    df_ws = (v_n + v_s) ** 2 / denom if denom > 0 else None
    return _t_summary(0.5 * (_mean(d_n) + _mean(d_s)), 0.5 * math.sqrt(v_n + v_s), df_ws,
                      n_N=len(d_n), n_S=len(d_s), mean_N=_mean(d_n), mean_S=_mean(d_s))


def _rejects(res: dict[str, Any], level: float) -> bool:
    """A test without a p value never rejects."""
    return res["p_one_sided"] is not None and res["p_one_sided"] < level


def bounded_mean_p(x: list[float], lower: float) -> float:
    """One-sided p value for a mean above 0 of independent values >= `lower`, without a t approximation.

    The product of 1 + bet * x has expectation <= 1 if no mean is above 0, for every bet up to 1 / -lower.
    """
    if min(x) < lower:
        raise ValueError(f"values below the lower bound {lower}")
    e = _mean([math.prod(1 + f / -lower * v for v in x) for f in BET_FRACTIONS])
    return min(1.0, 1 / e)


def exact_sign_flip_p(groups: list[list[float]]) -> float:
    """Exact one-sided sign-flip p value for the equal-weight mean of group means (values k/2)."""
    lcm = math.lcm(*(len(g) for g in groups))
    ints: list[int] = []
    for g in groups:
        for x in g:
            if abs(2 * x - round(2 * x)) > 1e-9:
                raise ValueError("sign-flip test expects multiples of 0.5")
            ints.append(round(2 * x) * (lcm // len(g)))
    observed = sum(ints)
    dist: dict[int, int] = {0: 1}
    for a in (abs(i) for i in ints if i):
        nxt: dict[int, int] = defaultdict(int)
        for s, c in dist.items():
            nxt[s + a] += c
            nxt[s - a] += c
        dist = nxt
    return sum(c for s, c in dist.items() if s >= observed) / sum(dist.values())


def pair_bootstrap_ci(groups: list[list[float]], *, b: int = BOOTSTRAP_B, seed: int = BOOTSTRAP_SEED) -> list[float]:
    """Percentile 95% CI; pairs are resampled within family, families keep equal weight."""
    rng = random.Random(seed)
    stats = sorted(sum(_mean(rng.choices(g, k=len(g))) for g in groups) / len(groups) for _ in range(b))
    return [_percentile(stats, 0.025), _percentile(stats, 0.975)]


# ---------------------------------------------------------------------------
# Pair table and gated tests
# ---------------------------------------------------------------------------
def strict_pass(rec: dict[str, Any]) -> bool:
    return _pass_under_convention(rec, strict_itt=True)


def answer_ok(rec: dict[str, Any]) -> bool:
    return _pass_under_convention(rec, strict_itt=False)


def primary_records(records: Iterable[dict[str, Any]]) -> list[dict[str, Any]]:
    rows = [r for r in records if r["arm"] in PRIMARY_ARMS]
    assert all(r["arm"] != EXTRA_ARM for r in rows)
    return rows


def pair_differences(
    records: Iterable[dict[str, Any]],
    *,
    outcome: Callable[[dict[str, Any]], bool] = strict_pass,
    models: tuple[str, ...] = MODELS,
) -> dict[str, list[dict[str, Any]]]:
    """Per family, one row per complete pair with `act`, `twin` and `did` (deep - shallow)."""
    cell: dict[tuple[str, str, str, str, str], float] = {}
    info: dict[tuple[str, str], dict[str, Any]] = {}
    for r in primary_records(records):
        key = (r["family"], r["pair_id"], r["role"], r["arm"], r["profile"])
        if key in cell:
            raise ValueError(f"Duplicate record {key}")
        cell[key] = 1.0 if outcome(r) else 0.0
        info.setdefault((r["family"], r["pair_id"]), {"city": r.get("city"), "dst_kind": r.get("dst_kind")})
    out: dict[str, list[dict[str, Any]]] = {f: [] for f in FAMILIES}
    for (fam, pid), meta in sorted(info.items()):
        diff: dict[str, float] = {}
        for role in ("active", "twin"):
            vals = [
                (cell.get((fam, pid, role, "deep", m)), cell.get((fam, pid, role, "shallow", m))) for m in models
            ]
            if any(a is None or b is None for a, b in vals):
                break
            diff[role] = _mean([a - b for a, b in vals])
        else:
            out[fam].append({"pair_id": pid, **meta, "act": diff["active"], "twin": diff["twin"],
                             "did": diff["active"] - diff["twin"]})
    return out


def _columns(pairs: dict[str, list[dict[str, Any]]]) -> dict[str, dict[str, list[float]]]:
    return {f: {k: [p[k] for p in pairs[f]] for k in ("act", "twin", "did")} for f in FAMILIES}


def _gate(h1: dict[str, Any], h2: dict[str, Any], h3: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """Fixed order H1, H2, then Holm over the families; a later test is open only if the earlier one passed."""
    h1["status"] = "passed" if _rejects(h1, ALPHA_ONE_SIDED) else "not_passed"
    h2["status"] = "gated_not_tested" if h1["status"] != "passed" else (
        "passed" if _rejects(h2, ALPHA_ONE_SIDED) else "not_passed")
    # A family without a p value keeps its place with p = 1, so the other one still faces the stricter level.
    for f in FAMILIES:
        h3[f]["holm_p"] = 1.0 if h3[f]["p_one_sided"] is None else h3[f]["p_one_sided"]
        h3[f].update(holm_level=None, status="gated_not_tested")
    if h2["status"] == "passed":
        still_open = True
        for level, f in zip(HOLM_LEVELS, sorted(FAMILIES, key=lambda f: h3[f]["holm_p"])):
            still_open = still_open and h3[f]["holm_p"] < level
            h3[f].update(holm_level=level, status="passed" if still_open else "not_passed")
    return {"H1": h1, "H2": h2, "H3_N": h3["N"], "H3_S": h3["S"]}


def gated_tests(pairs: dict[str, list[dict[str, Any]]]) -> dict[str, Any]:
    """The pre-registered tests."""
    col = _columns(pairs)
    return _gate(welch_two_family_test(col["N"]["act"], col["S"]["act"]),
                 welch_two_family_test(col["N"]["did"], col["S"]["did"]),
                 {f: one_sample_t(col[f]["did"]) for f in FAMILIES})


def conservative_check(pairs: dict[str, list[dict[str, Any]]], tests: dict[str, Any]) -> dict[str, Any]:
    """The same gate with bounded-mean p values: all pairs together for H1 and H2, one family each for H3."""
    col = _columns(pairs)

    def one(x: list[float], lower: float) -> dict[str, Any]:
        return {"n": len(x), "lower_bound": lower, "p_one_sided": bounded_mean_p(x, lower)}

    out = _gate(one(col["N"]["act"] + col["S"]["act"], -1.0), one(col["N"]["did"] + col["S"]["did"], -2.0),
                {f: one(col[f]["did"], -2.0) for f in FAMILIES})
    for name, r in out.items():
        r["wording"] = None if tests[name]["status"] != "passed" else (
            CONFIRMED_WORDING if r["status"] == "passed" else NOT_CONFIRMED_WORDING)
    return out


# ---------------------------------------------------------------------------
# Conclusion table
# ---------------------------------------------------------------------------
CONFIRMED_WORDING = "在题对相互独立的假设下，这项结论也不依赖 t 近似"
NOT_CONFIRMED_WORDING = "名义检验支持该方向，保守复核未确认"
SIZE_WORDING = {"at_least_15": "至少 15 点", "below_15": "小于 15 点", "undetermined": "大小未定"}
CONCLUSIONS: dict[str, dict[str, str]] = {
    "h1_h2_both_families": {
        "result": "H1、H2 通过，H3 两族均通过",
        "may_write": "两族平均，深工具在起作用题上通过率更高；两族各自的增益都在起作用题上更大。"
                     "写明比较的是在共同提供关键句和使用提示下的两版工具",
        "must_not_write": "每一族的深工具都更好（分族的 A 没有检验）；所有任务、工具或文字写法都如此",
    },
    "h1_h2_one_family": {
        "result": "H1、H2 通过，H3 仅一族通过",
        "may_write": "两族平均的增益在起作用题上更大；只有通过的那一族单独得到支持，另一族列估计和区间",
        "must_not_write": "两族都成立；两族效应不同（一个显著、另一个不显著不能证明这一点）",
    },
    "h1_h2_no_family": {
        "result": "H1、H2 通过，H3 两族均未通过",
        "may_write": "两族平均的增益在起作用题上更大，不能归到具体哪一族",
        "must_not_write": "在 N 上成立，或在 S 上成立",
    },
    "h1_only": {
        "result": "H1 通过，H2 未通过",
        "may_write": "两族平均，深工具在起作用题上通过率更高；没有确认增益随规则是否改变答案而变。H3 没有检验",
        "must_not_write": "增益来自关键规则",
    },
    "h1_not_passed": {
        "result": "H1 未通过",
        "may_write": "没有检出两族平均的增益，列 A 的估计和区间。H2、H3 没有检验",
        "must_not_write": "没有作用；用 A 的区间否定双重差分",
    },
}


def effect_size_label(h2: dict[str, Any]) -> str | None:
    """Size of the pooled difference in differences; None if H2 was not tested or has no interval."""
    if h2["status"] == "gated_not_tested" or h2["ci95"] is None:
        return None
    low, high = h2["ci95"]
    return "at_least_15" if low > SESOI else "below_15" if high < SESOI else "undetermined"


def select_conclusion(tests: dict[str, Any]) -> dict[str, Any]:
    passed = [f for f in FAMILIES if tests[f"H3_{f}"]["status"] == "passed"]
    if tests["H1"]["status"] != "passed":
        row = "h1_not_passed"
    elif tests["H2"]["status"] != "passed":
        row = "h1_only"
    else:
        row = ("h1_h2_no_family", "h1_h2_one_family", "h1_h2_both_families")[len(passed)]
    size = effect_size_label(tests["H2"])
    return {"row": row, **CONCLUSIONS[row], "families_passed": passed,
            "pooled_did_size": size, "pooled_did_size_wording": SIZE_WORDING.get(size or "")}


# ---------------------------------------------------------------------------
# Descriptive blocks
# ---------------------------------------------------------------------------
def _ci_only(d: list[float]) -> dict[str, Any]:
    if len(d) < 2:
        return {"n": len(d), "estimate": d[0] if d else None, "ci95": None}
    r = one_sample_t(d)
    return {"n": r["n"], "estimate": r["estimate"], "se": r["se"], "ci95": r["ci95"], "flag": r["flag"]}


def _group(records: list[dict[str, Any]], keys: tuple[str, ...]) -> dict[str, list[dict[str, Any]]]:
    out: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in records:
        out["/".join(str(r[k]) for k in keys)].append(r)
    return dict(sorted(out.items()))


def _count(values: Iterable[Any]) -> dict[str, int]:
    return dict(sorted(Counter(values).items()))


def _three(ps: list[dict[str, Any]]) -> dict[str, Any]:
    """A = deep - shallow on active items, T = the same on twins, I = A - T."""
    return {name: _ci_only([p[k] for p in ps]) for name, k in (("A", "act"), ("T", "twin"), ("I", "did"))}


def _rate(rows: list[dict[str, Any]], pred: Callable[[dict[str, Any]], bool]) -> dict[str, Any]:
    k = sum(1 for r in rows if pred(r))
    return {"k": k, "n": len(rows), "rate": k / len(rows) if rows else None}


def family_report(records: list[dict[str, Any]], pairs: dict[str, list[dict[str, Any]]]) -> dict[str, Any]:
    """What is always reported for each family, whatever the tests say."""
    out: dict[str, Any] = {}
    for f in FAMILIES:
        rows = [r for r in primary_records(records) if r["family"] == f]
        cells = _group(rows, ("role", "arm"))
        ok = {(r["role"], r["case"], r["arm"], r["profile"]): strict_pass(r) for r in rows}
        won: dict[str, Counter[str]] = {role: Counter(only_deep=0, only_shallow=0, both=0, neither=0) for role in ROLES}
        for (role, case, arm, m), deep in ok.items():
            shallow = ok.get((role, case, "shallow", m))
            if arm == "deep" and shallow is not None:
                won[role][{(1, 0): "only_deep", (0, 1): "only_shallow", (1, 1): "both", (0, 0): "neither"}[deep, shallow]] += 1
        out[f] = {
            **_three(pairs[f]),
            "pass_rate": {k: _rate(v, strict_pass) for k, v in cells.items()},
            "failed_runs_by_end": {k: _count(tr.run_end(r) for r in v if not strict_pass(r)) for k, v in cells.items()},
            "runs_by_winner": {role: dict(c) for role, c in won.items()},
            "a_by_t": {
                "values": list(DIFFERENCES),
                "rows_a_columns_t": [[sum(p["act"] == a and p["twin"] == t for p in pairs[f]) for t in DIFFERENCES] for a in DIFFERENCES],
            },
            "i_values": {f"{v:g}": n for v, n in sorted(Counter(p["did"] for p in pairs[f]).items())},
        }
    return out


def time_block_report(records: list[dict[str, Any]], pairs: dict[str, list[dict[str, Any]]]) -> list[dict[str, Any]] | None:
    """Mean differences over the course of the study: pairs in the order of their first run, in four equal parts."""
    first: dict[tuple[str, str], datetime] = {}
    for r in records:
        if not r.get("first_started_at"):
            return None
        key, t = (r["family"], r["pair_id"]), datetime.fromisoformat(r["first_started_at"])
        first[key] = min(t, first.get(key, t))
    rows = sorted(((first[f, p["pair_id"]], f, p) for f in FAMILIES for p in pairs[f]), key=lambda x: (x[0], x[1], x[2]["pair_id"]))
    out = []
    for b in range(TIME_BLOCKS):
        part = rows[b * len(rows) // TIME_BLOCKS: (b + 1) * len(rows) // TIME_BLOCKS]
        if part:
            means = {
                name: {"n_pairs": len(ps), **{q: _mean([p[k] for p in ps]) if ps else None for q, k in (("A", "act"), ("T", "twin"), ("I", "did"))}}
                for name, ps in (("all", [p for _, _, p in part]), *((f, [p for _, g, p in part if g == f]) for f in FAMILIES))
            }
            out.append({"block": b + 1, "first_start": part[0][0].isoformat(), "last_start": part[-1][0].isoformat(), **means})
    return out


def extra_arm_report(records: list[dict[str, Any]]) -> dict[str, Any]:
    """Descriptive only: the three tools on the same transit items on which the rule changes the answer."""
    rows = [r for r in records if r["family"] == "S" and r["role"] == "active"]
    ok = {(r["pair_id"], r["arm"], r["profile"]): float(strict_pass(r)) for r in rows}
    arms = ("shallow", EXTRA_ARM, "deep")
    used = {p: {a: _mean([ok[p, a, m] for m in MODELS]) for a in arms}
            for p in sorted({r["pair_id"] for r in rows}) if all((p, a, m) in ok for a in arms for m in MODELS)}
    sel = [r for r in rows if r["pair_id"] in used]
    return {
        "scope": "descriptive_only_not_in_any_test",
        "n_pairs": len(used),
        "pass_rate": {
            a: {"both_models": _rate([r for r in sel if r["arm"] == a], strict_pass),
                **{m: _rate([r for r in sel if r["arm"] == a and r["profile"] == m], strict_pass) for m in MODELS}}
            for a in arms
        },
        "contrasts": {name: _ci_only([v[x] - v[y] for v in used.values()]) for name, x, y in (
            ("clear_minus_shallow", EXTRA_ARM, "shallow"), ("deep_minus_clear", "deep", EXTRA_ARM), ("deep_minus_shallow", "deep", "shallow"))},
        "reading": "只列配对差和区间，没有事先定的数值界限",
    }


def token_ratio(records: list[dict[str, Any]]) -> dict[str, Any]:
    """Geometric-mean ratio of completion tokens, deep over shallow, same item and model.

    Usage that is missing or zero gives no ratio; such runs are counted, never dropped in silence.
    """
    rows = primary_records(records)
    tok = {(r["profile"], r["case"], r["arm"]): r.get("completion_tokens") for r in rows}
    out: dict[str, dict[str, Any]] = {}
    logs: dict[str, list[float]] = defaultdict(list)
    for r in rows:
        value, other = r.get("completion_tokens"), tok.get((r["profile"], r["case"], "shallow"))
        for key in (r["family"], f"{r['family']}/{r['role']}", f"{r['family']}/{r['profile']}"):
            c = out.setdefault(key, {"n": 0, "gmr": None, "n_left_out": 0, "runs_missing": 0, "runs_zero": 0})
            c["runs_missing"] += value is None
            c["runs_zero"] += value == 0
            if r["arm"] == "deep":
                if value and other:
                    logs[key].append(math.log(value / other))
                else:
                    c["n_left_out"] += 1
    for key, v in logs.items():
        out[key].update(n=len(v), gmr=math.exp(_mean(v)))
    return dict(sorted(out.items()))


def late_reply(rec: dict[str, Any]) -> bool:
    return (rec.get("last_reply_s") or 0.0) > rn.PINNED_MAX_ATTEMPT_SECONDS


def sensitivity_report(records: list[dict[str, Any]], pairs: dict[str, list[dict[str, Any]]]) -> dict[str, Any]:
    """None of this changes a decision. Every variant repeats the whole gate on changed data."""
    def variant(outcome: Callable[[dict[str, Any]], bool]) -> dict[str, Any]:
        return gated_tests(pair_differences(records, outcome=outcome))

    main = primary_records(records)
    col = _columns(pairs)
    groups = {"H1": [col[f]["act"] for f in FAMILIES], "H2": [col[f]["did"] for f in FAMILIES],
              **{f"H3_{f}": [col[f]["did"]] for f in FAMILIES}}
    cities = sorted({str(p["city"]) for f in FAMILIES for p in pairs[f]})
    without = {c: {f: [p for p in pairs[f] if str(p["city"]) != c] for f in FAMILIES} for c in cities}
    by_model = {m: pair_differences(records, models=(m,)) for m in MODELS}
    return {
        "late_reply_counts_as_failed": {
            "n_runs_changed": sum(strict_pass(r) and late_reply(r) for r in main),
            "n_runs_without_time": sum(r.get("last_reply_s") is None for r in main),
            "tests": variant(lambda r: strict_pass(r) and not late_reply(r)),
        },
        "repeated_run_counts_as_failed": {
            "n_runs_changed": sum(strict_pass(r) and (r.get("attempt_number") or 1) > 1 for r in main),
            "tests": variant(lambda r: strict_pass(r) and (r.get("attempt_number") or 1) == 1),
        },
        "answer_only": {
            "n_runs_changed": sum(answer_ok(r) and not strict_pass(r) for r in main),
            "tests": variant(answer_ok),
        },
        "exact_sign_flip_p_one_sided": {name: exact_sign_flip_p(g) for name, g in groups.items()},
        "leave_one_city_out": {c: gated_tests(ps) for c, ps in without.items() if all(len(ps[f]) >= 2 for f in FAMILIES)},
        "by_model": {m: {f: _three(ps[f]) for f in FAMILIES} for m, ps in by_model.items()},
        "s_by_transition": {k: _three([p for p in pairs["S"] if p["dst_kind"] == k]) for k in ("spring", "fallback")},
        "appendix_pair_bootstrap_ci95": {name: pair_bootstrap_ci(g) for name, g in groups.items()},
    }


def text_reference(records: list[dict[str, Any]], repo_root: Path = REPO_ROOT) -> dict[str, Any]:
    """Text-rule pass rates of earlier studies on the same stratum, as a rough cross-batch reference."""
    out: dict[str, Any] = {
        "caveat": "跨批次对照：题目、时间和提示都不同，只能当近似；本实验没有文字臂，不计算占比。"
                  "旧的春季公交题有漏洞，用当地钟面时间相加也能答对，文字规则通过率偏高，"
                  "所以另列去掉维也纳、柏林、墨尔本春季题之后的通过率",
    }

    def loophole_cases(registry_file: str, suite: str) -> set[str]:
        entries = json.loads((repo_root / "benchmarks" / registry_file).read_text(encoding="utf-8"))["entries"]
        return {e["case"] for e in entries if e.get("suite") == suite and e["family"] == "RQ2_S"
                and e["window"][-1] == "spring" and e["city"] in SPRING_LOOPHOLE_CITIES}

    loophole = {
        "main_study": loophole_cases("BURNED_REGISTRY_POSTPREG.json", "rq2_rns_confirmatory_7000"),
        "authorship_study": loophole_cases("BURNED_REGISTRY_P3.json", "rq2_p3_eval"),
    }
    stratum = {"N": "h2", "S": "h3"}
    sources: dict[str, tuple[str, str]] = {
        "authorship_study": ("results/rq2_p3/p3_public_records.json", "a5_H"),
        "authorship_study_road_redo": ("results/rq2_p3_n_v2/p3_n_v2_public_records.json", "a5_H"),
    }
    for fam in FAMILIES:
        rows_of: dict[str, list[dict[str, Any]]] = {}
        for m in MODELS:
            p = repo_root / f"results/rq2_confirmatory/{m}/{fam}/rq2_records.json"
            if p.is_file():
                rows = json.loads(p.read_text(encoding="utf-8"))["a5_passive_ksys"].values()
                rows_of[f"main_study/{m}"] = [r for r in rows if r["stratum"] == stratum[fam]]
        for name, (rel, arm) in sources.items():
            p = repo_root / rel
            data = json.loads(p.read_text(encoding="utf-8")).get(fam) if p.is_file() else None
            # The first authorship-study road pool had an incomplete prompt and was replaced by the redo.
            if not data or (fam == "N" and name == "authorship_study"):
                continue
            for m in MODELS:
                rows_of[f"{name}/{m}"] = [r for r in data[m][arm].values() if r["stratum"] == stratum[fam]]
        here = [r for r in primary_records(records) if r["family"] == fam and r["role"] == "active"]
        out[fam] = {
            "text_rules_earlier": {k: _rate(rows, strict_pass) for k, rows in rows_of.items()},
            "this_study_active": {a: _rate([r for r in here if r["arm"] == a], strict_pass) for a in PRIMARY_ARMS},
        }
        if fam == "S":
            out[fam]["text_rules_earlier_without_spring_loophole"] = {
                k: _rate([r for r in rows if r["case"] not in loophole[k.split("/")[0]]], strict_pass)
                for k, rows in rows_of.items()
            }
    return out


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------
def expected_jobs(manifest: dict[str, Any], mode: str) -> list[dict[str, Any]]:
    return [
        {"profile": prof, "family": m["rq2_family"], "arm": arm, "case": m["case"], "pair_id": m["pair_id"],
         "role": m["role"], "city": m["city"], "dst_kind": m.get("dst_kind"), "service_date": m.get("service_date"),
         "utc_window": m["window"][1:3] if m["rq2_family"] == "S" and m.get("window") else None}
        for prof in MODELS for m in manifest["instances"] for arm in rn.arms_for(m["rq2_family"], m["role"], mode)
    ]


def _attempt_dir(runs_root: Path, j: dict[str, Any]) -> Path:
    return runs_root / j["profile"] / j["family"] / j["arm"] / j["case"]


def load_manifest(instances_dir: Path, mode: str) -> dict[str, Any]:
    manifest = json.loads((instances_dir / "manifest.json").read_text(encoding="utf-8"))
    if manifest.get("mode") != f"v3_depth_{mode}":
        raise SystemExit(f"REFUSED: instances are {manifest.get('mode')!r}, not v3_depth_{mode}")
    return manifest


def _repeat_reason(end: dict[str, Any]) -> str:
    """Why an attempt was repeated, from its end line.

    A sandbox failure is logged as `transport_error` with 0 turns, whatever the model had done by then. No request
    failed in it, so it has no `error_elapsed_s`, and `last_reply_s` tells whether the model had replied.
    """
    term = str(end.get("termination"))
    if term == "transport_error" and end.get("error_elapsed_s") is None:
        term = "infra_error"
    code = re.search(r"HTTP (\d{3})", str(end.get("error") or "")) if term != "infra_error" else None
    replied = end.get("llm_turns") or end.get("last_reply_s") is not None
    return term + (f" HTTP {code.group(1)}" if code else "") + ("" if replied else " before the first reply")


def attempt_history(path: Path) -> dict[str, dict[str, Any]]:
    """Per run of one model: start of the first attempt and why each attempt without a result had none."""
    out: dict[str, dict[str, Any]] = {}
    running: set[str] = set()
    for row in rn.RunLog.read(path):
        h = out.setdefault(row["run"], {"first_started_at": None, "repeat_reasons": []})
        if row["event"] == "start":
            h["first_started_at"] = h["first_started_at"] or row["started_at"]
            if row["run"] in running:
                h["repeat_reasons"].append("cut off")
            running.add(row["run"])
        else:
            running.discard(row["run"])
            if not row["settled"]:
                h["repeat_reasons"].append(_repeat_reason(row))
    return out


def read_runs(runs_root: Path, jobs: list[dict[str, Any]]) -> list[tuple[dict[str, Any], dict[str, Any]]]:
    """(job, saved end) of every run that left a result, checked against the record of the attempts.

    The end of a run whose latest attempt was cut off is replaced, so that it counts as one to repeat.
    """
    models = sorted({j["profile"] for j in jobs})
    logs = {m: rn.RunLog(runs_root / m / "attempts.jsonl") for m in models}
    history = {m: attempt_history(runs_root / m / "attempts.jsonl") for m in models}
    out, unrecorded = [], []
    for j in jobs:
        path = _attempt_dir(runs_root, j) / "result.json"
        if not path.is_file():
            continue
        log, run = logs[j["profile"]], f"{j['family']}/{j['arm']}/{j['case']}"
        res = json.loads(path.read_text(encoding="utf-8"))
        if log.started[run] and log.cut_off(run):
            res = {"termination": "cut_off"}
        elif not log.started[run] or res.get("attempt_number") != log.started[run]:
            unrecorded.append(f"{j['profile']}/{run}")
        out.append((j, {**res, **history[j["profile"]].get(run, {})}))
    if unrecorded:
        raise SystemExit("REFUSED: these results do not fit attempts.jsonl:\n" + "\n".join(unrecorded))
    return out


def runs_to_repeat(rows: Iterable[dict[str, Any]]) -> list[str]:
    """Runs whose end says nothing about the model, so they are no result yet (see `run_rq2_v3_depth.is_settled`)."""
    return [f"{r['profile']}/{r['family']}/{r['arm']}/{r['case']} ({r['termination']})" for r in rows if not rn.is_settled(r)]


def assert_unblinding_allowed(n_found: int, to_repeat: list[str], *, allow_partial: bool) -> None:
    if allow_partial:
        return
    if n_found != EXPECTED_FORMAL_RECORDS:
        raise SystemExit(f"REFUSED: {n_found} of {EXPECTED_FORMAL_RECORDS} runs found; unblinding needs all of them")
    if to_repeat:
        raise SystemExit(f"REFUSED: {len(to_repeat)} runs have no result yet; start the runner again to repeat them:\n"
                         + "\n".join(to_repeat))


def check_run_provenance(instances_dir: Path, runs_root: Path) -> dict[str, Any]:
    """Refuse unless both models ran the frozen code on this pool after its publication; return what the report cites."""
    here = rn.collect_provenance()
    manifest_sha = hashlib.sha256((instances_dir / "manifest.json").read_bytes()).hexdigest()
    problems: list[str] = []
    configs: dict[str, dict[str, Any]] = {}
    config_sha: dict[str, str] = {}
    for m in MODELS:
        path = runs_root / m / "config.json"
        if not path.is_file():
            problems.append(f"{m}: config.json is missing")
            continue
        raw = path.read_bytes()
        config_sha[m] = hashlib.sha256(raw).hexdigest()
        cfg = configs[m] = json.loads(raw)
        want = {"mode": "v3_depth_formal_unscored", "profile": m, "instances_manifest_file_sha256": manifest_sha,
                "n_jobs": rn.EXPECTED_JOBS_PER_PROFILE["formal"], "model_override": None}
        problems += [f"{m}: {k} is {cfg.get(k, 'missing')!r}, expected {v!r}" for k, v in want.items()
                     if cfg.get(k, "missing") != v]
        if not rn.is_local_url(cfg.get("api_base_url") or ""):
            problems.append(f"{m}: api_base_url is {cfg.get('api_base_url', 'missing')!r}, not a local address")
        ran = cfg.get("provenance", {}).get("file_sha256", {})
        problems += [f"{m}: ran with a different {rel}" for rel in FROZEN_PATHS if ran.get(rel) != here["file_sha256"][rel]]
        problems += [f"{m}: config.json has no {k}" for k in ("release", "generation_receipt", "blind_check_receipt") if not cfg.get(k)]
    if problems:
        raise SystemExit("REFUSED: the runs do not match the frozen study:\n" + "\n".join(problems))
    release = configs[MODELS[0]]["release"]
    published = {"release": release, **require_receipts(instances_dir, release)}
    problems = [f"{m}: another {k}" for m, cfg in configs.items() for k, v in published.items() if cfg[k] != v]
    # The generator and the runner checked the Release before they began; this repeats it from what they left on disk.
    commit = tag_commit()
    if release["commit"] != commit:
        problems.append(f"the Release is of commit {release['commit'][:12]}, but tag {TAG_NAME} points to {commit[:12]}")
    since = datetime.fromisoformat(release["published_at"])
    first = {"items generated": published["generation_receipt"]["generated_at"]}
    for m in MODELS:
        starts = [r["started_at"] for r in rn.RunLog.read(runs_root / m / "attempts.jsonl") if r["event"] == "start"]
        launches = rn.RunLog.read(runs_root / m / "launches.jsonl")
        if not starts or not launches:
            problems.append(f"{m}: attempts.jsonl or launches.jsonl records no start")
            continue
        first[f"{m}: first run started"] = min(starts, key=datetime.fromisoformat)
        problems += [f"{m}: launch {r['launch_id']} ran commit {str(r['git_head'])[:12]}" for r in launches if r["git_head"] != commit]
    problems += [f"{what} at {t}, not after the Release ({release['published_at']})"
                 for what, t in first.items() if datetime.fromisoformat(t) <= since]
    if problems:
        raise SystemExit("REFUSED: the runs do not belong to this Release and pool:\n" + "\n".join(problems))
    return {"git_head": here["git_head"], "tag": TAG_NAME, "tag_commit": commit, "instances_manifest_file_sha256": manifest_sha,
            "config_sha256": config_sha, "first_after_release": first, **published}


def _has_only_finite_numbers(x: Any) -> bool:
    todo = [x]
    while todo:
        v = todo.pop()
        if isinstance(v, dict):
            todo.extend(v.values())
        elif isinstance(v, list):
            todo.extend(v)
        elif isinstance(v, (int, float)):
            try:
                if not math.isfinite(v):
                    return False
            except OverflowError:  # a whole number beyond the range of `float`
                return False
    return True


def read_answer(path: Path) -> tuple[Any, str | None]:
    """The parsed answer (None without a file, the raw text if it cannot be parsed) and why it cannot be scored."""
    if not path.is_file():
        return None, None
    raw = path.read_text(encoding="utf-8", errors="replace")
    try:
        answer = json.loads(raw)
    except Exception as exc:  # noqa: BLE001 - text that is no JSON, nesting without end, a number with too many digits
        return raw, f"not_parsed: {type(exc).__name__}"
    return (raw if answer is None else answer), None if _has_only_finite_numbers(answer) else "number_not_finite"


def score_parsed(truth: dict[str, Any], answer: Any, unusable: str | None) -> tuple[bool, str | None]:
    """(passed, why the answer could not be scored). An answer that cannot be scored has not passed.

    The first check makes sure that an error in the scorer comes from the answer and never from the item.
    """
    if not score_answer(truth, truth["answer"])["pass"]:
        raise SystemExit("REFUSED: the stored answer of an item does not pass its own check")
    if unusable or not isinstance(answer, dict):
        return False, unusable
    try:
        return score_answer(truth, answer)["pass"], None
    except Exception as exc:  # noqa: BLE001
        return False, f"not_scored: {type(exc).__name__}"


def score_attempt(instances_dir: Path, runs_root: Path, job: dict[str, Any], res: dict[str, Any]) -> dict[str, Any]:
    """Score one settled run and note what its commands and scripts show; `res` comes from `read_runs`.

    `pass` depends on the answer file alone. Everything read from commands and scripts goes through `steps`.
    """
    adir, fam, arm = _attempt_dir(runs_root, job), job["family"], job["arm"]
    hidden = instances_dir / job["case"] / "hidden"
    truth = json.loads((hidden / "truth.json").read_text(encoding="utf-8"))
    variants = json.loads((hidden / "audit.json").read_text(encoding="utf-8"))["variants"]
    answer, unusable = read_answer(adir / "answer.json")
    passed, unusable = score_parsed(truth, answer, unusable)
    steps = tr.Steps()
    call = steps("tool_call", None, inv.annotate_attempt_invocation_v2, adir, fam)
    code = steps("executed_code", None, tr.executed_code, adir)
    rec = {
        **job,
        **{k: res.get(k) for k in (
            "termination", "llm_turns", "attempt_errors", "error_elapsed_s", "interface_error_after_limit",
            "last_reply_s", "attempt_number", "first_started_at", "repeat_reasons", "workspace_tools", "seconds",
            "completion_tokens", "prompt_tokens")},
        "pass": passed, "unusable_answer": unusable,
        # None in one of the next fields: the step failed, see `undetermined_steps`.
        **{k: call[name] if call else None for k, name in (
            ("tool_called", "command_matched"), ("tool_completed", "tool_process_ok"), ("tool_output_used", "downstream_consumed"))},
        "read_tool_source_or_help": steps("read_tool_source_or_help", None, tr.read_tool_source_or_help, adir, rn.TOOL_NAMES[fam], call)
        if call else None,
        "failure": None,
    }
    if arm == "deep":
        rec["deep_output"] = steps("deep_output", "undetermined", tr.deep_output_use, adir, fam)
        rec["anchor_from_print"] = steps("anchor_from_print", None, tr.anchor_taken_from_print, adir) if fam == "S" else False
    else:
        unknown = dict.fromkeys(tr.SHALLOW_ERRORS)
        rec.update(steps("shallow_format_errors", unknown, tr.shallow_format_errors, adir, fam, call) if call else unknown)
    common = {"res": rec, "role": job["role"], "arm": arm, "answer": answer, "truth": truth, "variants": variants, "steps": steps}
    if fam == "S":
        day = datetime.strptime(str(job["service_date"]), "%Y%m%d").date()
        start, end = (datetime.fromisoformat(x) for x in job["utc_window"])
        known = code is not None
        rec["window_filter"] = steps("window_filter", tr.WINDOW_UNKNOWN, tr.window_filter, code, start, end, day) if known else tr.WINDOW_UNKNOWN
        rec["equivalent_origins"] = steps("equivalent_origins", None, tr.equivalent_origins, code, start, day) if known else None
        if not strict_pass(rec):
            rec["failure"] = tr.s_failure_record(
                **common, local_clock=json.loads((hidden / "local_clock.json").read_text(encoding="utf-8"))["values"],
                code=code or [], service_date=str(job["service_date"]), window=rec["window_filter"],
                dates_requested=steps("requested_service_dates", set(), tr.requested_service_dates, adir))
    elif not strict_pass(rec):
        def mentions(name: str, *patterns: str) -> bool | None:
            return steps(name, None, lambda: all(tr.code_mentions(adir, p) for p in patterns))

        rec["failure"] = tr.n_failure_record(
            **common, has_code=bool(code), opened_restrictions=mentions("opened_restrictions_table", r"restrictions_parsed"),
            parsed_osm_relations=mentions("parsed_osm_restrictions", r"\.osm\b", r"^restriction|^relation$"),
            read_turn_graph=arm == "deep" and (None if rec["deep_output"] == "undetermined" else rec["deep_output"] == "read"))
    rec["undetermined_steps"] = steps.failed
    return rec


# ---------------------------------------------------------------------------
# Reports
# ---------------------------------------------------------------------------


def repeat_report(records: list[dict[str, Any]]) -> dict[str, Any]:
    """How often runs were repeated and why, for every condition."""
    return {
        k: {"n_runs": len(v), "n_repeated": sum(bool(r.get("repeat_reasons")) for r in v),
            "reasons": _count(x for r in v for x in r.get("repeat_reasons") or ())}
        for k, v in _group(records, ("family", "arm", "profile")).items()
    }


def _failed_steps(rec: dict[str, Any]) -> dict[str, str]:
    return rec.get("undetermined_steps") or {}


def failure_report(records: list[dict[str, Any]]) -> dict[str, Any]:
    """The five notes on every failed run, counted per condition. They describe answers and code, not causes."""
    out = {}

    def lost(rows: list[dict[str, Any]], steps: frozenset[str]) -> list[str]:
        """One `undetermined` for every failed run in which one of these steps could not be done."""
        return ["undetermined" for r in rows if r.get("failure") and steps & _failed_steps(r).keys()]

    for k, v in _group(records, ("family", "arm", "role")).items():
        fails = [r["failure"] for r in v if r.get("failure")]
        several = [h for f in fails if len(h := tr.hits(f)) > 1]
        out[k] = {
            "n_runs": len(v), "n_failed": len(fails),
            "end": _count(f["end"] for f in fails),
            "answer_file": _count(f["answer_file"] for f in fails),
            "matching_methods": _count([*(m for f in fails for m in f["matching_methods"]), *lost(v, frozenset({"matching_methods"}))]),
            "code_evidence": _count([*(e for f in fails for e in f["code_evidence"]), *lost(v, tr.CODE_STEPS[v[0]["family"]])]),
            "category": _count(f["category"] for f in fails),
            **({"wrong_targets": _count(f["wrong_targets"] for f in fails if f["wrong_targets"])} if k.startswith("N/") else {}),
            "n_with_several_hits": len(several), "combinations": _count(" + ".join(h) for h in several),
        }
    return out


def _rate_known(rows: list[dict[str, Any]], key: str) -> dict[str, Any]:
    """Share of the runs for which the step gave an answer, and the number of the other runs."""
    known = [r for r in rows if r.get(key) is not None]
    return {**_rate(known, lambda r: bool(r[key])), "undetermined": len(rows) - len(known)}


def unusable_report(records: list[dict[str, Any]]) -> dict[str, Any]:
    """Odd content that could not be read: answers (they count as not passed) and descriptive steps (undetermined)."""
    return {
        "answers": {k: _count(r["unusable_answer"] for r in v) for k, v in
                    _group([r for r in records if r.get("unusable_answer")], ("family", "arm", "role")).items()},
        "steps": {k: _count(f"{step}: {kind}" for r in v for step, kind in _failed_steps(r).items()) for k, v in
                  _group([r for r in records if _failed_steps(r)], ("family", "arm", "role")).items()},
    }


def mechanism_report(records: list[dict[str, Any]], manifest: dict[str, Any] | None) -> dict[str, Any]:
    deep = [r for r in records if r["arm"] == "deep"]
    transit = _group([r for r in records if r["family"] == "S" and r.get("window_filter")], ("arm", "role"))
    return {
        "tool_use": {
            k: {"called": _rate_known(v, "tool_called"), "completed": _rate_known(v, "tool_completed"),
                "read_tool_source_or_help": _rate_known(v, "read_tool_source_or_help"),
                "tool_files_changed": _rate(v, lambda r: bool((r.get("workspace_tools") or {}).get("changed")))}
            for k, v in _group(records, ("family", "arm", "profile")).items()
        },
        "deep_output": {
            k: {**{s: _rate(v, lambda r, s=s: r.get("deep_output") == s) for s in ("read", "dynamic_column", "not_found", "undetermined")},
                **({"anchor_from_print": _rate_known(v, "anchor_from_print")} if k.startswith("S/") else {})}
            for k, v in _group(deep, ("family", "profile")).items()
        },
        "failures": failure_report(records),
        "s_failure_categories_by_transition": {
            k: _count(r["failure"]["category"] for r in v if r.get("failure"))
            for k, v in _group([r for r in records if r["family"] == "S"], ("arm", "role", "dst_kind")).items()
        },
        "s_method_note": S_METHOD_NOTE,
        "s_window_filter": {
            k: {d: {s: sum(r["window_filter"][d] == s for r in v) for s in tr.WINDOW_STATES} for d in ("target_day", "previous_day")}
            for k, v in transit.items()
        },
        "s_equivalent_origins": {
            k: {"n_runs": len(v), "found": _count(o for r in v for o in (["undetermined"] if r["equivalent_origins"] is None else r["equivalent_origins"])),
                "passed_among_found": _rate([r for r in v if r["equivalent_origins"]], strict_pass)}
            for k, v in transit.items()
        },
        "completion_token_ratio_deep_over_shallow": token_ratio(records),
        "n_pair_median_distance_m": [
            {"pair_id": p["pair_id"], "city": p["city"], "active": p["median_distance_active_m"],
             "twin": p["median_distance_twin_m"], "ratio": p["median_distance_ratio"]}
            for p in (manifest or {}).get("pairs", []) if p["family"] == "N"
        ],
        "redraws_by_city": (manifest or {}).get("redraws_by_city"),
    }


def analyze_records(
    records: list[dict[str, Any]], *, manifest: dict[str, Any] | None = None, allow_partial: bool = False,
) -> dict[str, Any]:
    """Full formal analysis on scored records."""
    assert_unblinding_allowed(len(records), runs_to_repeat(records), allow_partial=allow_partial)
    pairs = pair_differences(records)
    if not allow_partial and any(len(pairs[f]) != PAIRS_PER_FAMILY for f in FAMILIES):
        raise SystemExit(f"REFUSED: complete pairs are {({f: len(pairs[f]) for f in FAMILIES})}, expected {PAIRS_PER_FAMILY} each")
    tests = gated_tests(pairs)
    return {
        "study": "tool_depth_v3",
        "partial_unit_test_only": allow_partial,
        "n_records": len(records),
        "n_pairs": {f: len(pairs[f]) for f in FAMILIES},
        "tests": tests,
        "conclusion": select_conclusion(tests),
        "conservative_check": conservative_check(pairs, tests),
        "families": family_report(records, pairs),
        "pass_rate_by_model": {
            k: _rate(v, strict_pass) for k, v in _group(records, ("family", "role", "arm", "profile")).items()
        },
        "extra_arm": extra_arm_report(records),
        "sensitivity": sensitivity_report(records, pairs),
        "repeated_runs": repeat_report(records),
        "time_blocks": time_block_report(records, pairs),
        "mechanism": mechanism_report(records, manifest),
        "unusable": unusable_report(records),
        "text_reference": text_reference(records),
        "pairs": pairs,
    }


def formal_report(instances_dir: Path, runs_root: Path, *, allow_partial: bool = False) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """`allow_partial` exists for unit tests only and has no command-line switch."""
    if not allow_partial:
        assert_v3_depth_prereg_ready(True)
    manifest = load_manifest(instances_dir, "formal")
    provenance = None if allow_partial else check_run_provenance(instances_dir, runs_root)
    runs = read_runs(runs_root, expected_jobs(manifest, "formal"))
    to_repeat = runs_to_repeat({**res, **j} for j, res in runs)
    assert_unblinding_allowed(len(runs), to_repeat, allow_partial=allow_partial)
    require_item_files(instances_dir, manifest["instances"])
    records = [score_attempt(instances_dir, runs_root, j, res) for j, res in runs]
    return {"provenance": provenance, **analyze_records(records, manifest=manifest, allow_partial=allow_partial)}, records


def busy_seconds(spans: list[tuple[float, float]]) -> tuple[float, list[float]]:
    """Seconds from the first start to the last end without idle gaps above `IDLE_GAP_S`, and the gaps."""
    spans = sorted(spans)
    end = spans[0][1]
    gaps: list[float] = []
    for start, stop in spans[1:]:
        if start - end > IDLE_GAP_S:
            gaps.append(start - end)
        end = max(end, stop)
    return end - spans[0][0] - sum(gaps), gaps


def formal_cost_estimate(cu_total: dict[str, float], rows: list[dict[str, Any]]) -> dict[str, Any]:
    """CU of the formal runs without booting and loading: seconds per run and CU per second from the pilot."""
    out: dict[str, Any] = {"note": "每次耗时取自这次先导；附加组按公交浅版的耗时算；不含开机和装模型"}
    for m, cu in cu_total.items():
        secs = {(f, arm): [r["seconds"] for r in rows if (r["profile"], r["family"], r["arm"]) == (m, f, arm)]
                for f in ("N", "S") for arm in PRIMARY_ARMS}
        if any(not sum(v) for v in secs.values()):
            return {**out, "cu_total": None}
        mean = {k: _mean(v) for k, v in secs.items()}
        mean["S", EXTRA_ARM] = mean["S", "shallow"]
        per_second = cu / sum(sum(v) for v in secs.values())
        out[m] = {"cu_per_run_second": per_second, "cu": per_second * sum(n * mean[k] for k, n in FORMAL_RUNS_PER_MODEL.items())}
    return {**out, "cu_total": sum(out[m]["cu"] for m in cu_total) if set(cu_total) == set(MODELS) else None}


def pilot_report(instances_dir: Path, runs_root: Path, *, cu_per_hour: float = CU_PER_HOUR) -> dict[str, Any]:
    """Process checks only. Opens neither `hidden/` nor `answer.json` and reports no outcome."""
    manifest = load_manifest(instances_dir, "pilot")
    jobs = expected_jobs(manifest, "pilot")
    runs = read_runs(runs_root, jobs)
    to_repeat = runs_to_repeat({**res, **j} for j, res in runs)
    rows: list[dict[str, Any]] = []
    spans: dict[str, list[tuple[float, float]]] = defaultdict(list)
    for j, res in runs:
        adir = _attempt_dir(runs_root, j)
        call = inv.annotate_attempt_invocation_v2(adir, j["family"])
        row = {**j, "called": call["command_matched"], "completed": call["tool_process_ok"],
               "seconds": float(res.get("seconds") or 0.0), "end": str(res["termination"]),
               "repeat_reasons": res.get("repeat_reasons")}
        if j["arm"] == "deep":
            row["output"] = tr.deep_output_use(adir, j["family"])
        else:
            row["errors"] = tr.shallow_format_errors(adir, j["family"], call)
        if res.get("started_at") and res.get("finished_at"):
            spans[j["profile"]].append((float(res["started_at"]), float(res["finished_at"])))
        rows.append(row)
    busy = {p: busy_seconds(v) for p, v in spans.items()}
    hours = {p: s / 3600 for p, (s, _) in busy.items()}
    cu_total = {p: h * cu_per_hour for p, h in hours.items()}
    n_by = Counter(r["profile"] for r in rows)
    shallow = [r for r in rows if r["arm"] == "shallow"]
    requirements = []
    for f in ("N", "S"):
        for a in PRIMARY_ARMS:
            k = sum(r["called"] for r in rows if (r["family"], r["arm"]) == (f, a))
            requirements.append({"item": f"tool_called/{f}/{a}", "value": k, "of": PILOT_RUNS_PER_TOOL,
                                 "required": f">= {PILOT_MIN_CALLED}", "met": k >= PILOT_MIN_CALLED})
        # A column chosen by a variable cannot be read off the code: it counts as not read and is shown on its own.
        used = Counter(r["output"] for r in rows if (r["family"], r["arm"]) == (f, "deep") and r["completed"])
        requirements.append({
            "item": f"deep_output_read/{f}", "value": used["read"], "of": used.total(), "required": f">= {PILOT_MIN_READ:.0%}",
            "met": used.total() > 0 and used["read"] >= PILOT_MIN_READ * used.total(), "of_which_undetermined": used["dynamic_column"]})
        errors = [r["errors"] for r in shallow if r["family"] == f]
        k = sum(e["output_parse_error"] for e in errors)
        requirements.append({"item": f"shallow_output_parse_error/{f}", "value": k, "of": len(errors), "required": "0", "met": not k,
                             "not_counted": {x: sum(e[x] for e in errors) for x in ("late_hour_error", "mended_lookup_error")}})
    requirements.append(
        {"item": "runs_without_a_result", "value": len(to_repeat) + len(jobs) - len(runs), "of": len(jobs), "required": "0",
         "met": not to_repeat and len(runs) == len(jobs)})
    return {
        "study": "tool_depth_v3_pilot",
        "n_runs": len(rows),
        "n_expected": len(jobs),
        "requirements": requirements,
        "all_requirements_met": all(r["met"] for r in requirements),
        "runs_to_repeat": to_repeat,
        "repeated_runs": repeat_report(rows),
        "run_ends": {k: _count(r["end"] for r in v) for k, v in _group(rows, ("profile", "family", "arm")).items()},
        "tool_called_by_model": {k: _rate(v, lambda r: r["called"]) for k, v in _group(rows, ("family", "arm", "profile")).items()},
        # Denominators of the requirements `deep_output_read`.
        "deep_tool_completed": {k: _rate(v, lambda r: r["completed"])
                                for k, v in _group([r for r in rows if r["arm"] == "deep"], ("family",)).items()},
        "shallow_tool_never_completed": sum(r["errors"]["tool_never_completed"] for r in shallow),
        "seconds_per_run": {
            k: {"mean": _mean([r["seconds"] for r in v]), "max": max(r["seconds"] for r in v)}
            for k, v in _group(rows, ("profile", "family", "arm")).items()
        },
        "seconds_note": "耗时只记录，不设界限",
        "cu": {
            "cu_per_hour": cu_per_hour,
            "wall_hours": hours,
            "idle_gaps_removed_minutes": {p: [round(g / 60, 1) for g in gaps] for p, (_, gaps) in busy.items()},
            "cu_total": cu_total,
            "cu_per_run": {p: c / n_by[p] for p, c in cu_total.items()},
            "formal_estimate": formal_cost_estimate(cu_total, rows),
            "note": "按首次开始到末次结束的墙钟折算，不含开机和装模型；相邻两次任务之间超过 10 分钟的空档已扣除，"
                    "见 idle_gaps_removed_minutes",
        },
    }


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Analyze the tool-depth study")
    ap.add_argument("--mode", choices=("pilot", "formal"), required=True)
    ap.add_argument("--instances-dir", required=True)
    ap.add_argument("--runs-root", required=True)
    ap.add_argument("--out", required=True, help="Report JSON path")
    ap.add_argument("--text-out", default=None, help="Optional path of the report as Markdown (formal mode)")
    ap.add_argument("--records-out", default=None, help="Optional scored-records JSON path (formal mode)")
    ap.add_argument("--cu-per-hour", type=float, default=CU_PER_HOUR)
    return ap


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    inst, runs = Path(args.instances_dir), Path(args.runs_root)
    if args.mode == "pilot":
        rep = pilot_report(inst, runs, cu_per_hour=args.cu_per_hour)
        text = json.dumps(rep, indent=2, ensure_ascii=False)
    else:
        rep, records = formal_report(inst, runs)
        text = render_text(rep)
        if args.text_out:
            Path(args.text_out).write_text(text, encoding="utf-8")
        if args.records_out:
            Path(args.records_out).write_text(json.dumps(records, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    Path(args.out).write_text(json.dumps(rep, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

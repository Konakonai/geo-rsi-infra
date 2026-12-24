#!/usr/bin/env python3
"""Tool-depth study: scoring, gated tests, mechanism diagnostics and conclusion selection.

Primary outcome: strict in-budget pass (`scripts/audit_review_remediation.py::_pass_under_convention`
with `strict_itt=True`). For pair i, averaged over the two models:
    d_act  = deep - shallow on the active instance
    d_twin = deep - shallow on the twin instance
    DiD    = d_act - d_twin
Fixed-order gate (one-sided, total FWER <= 0.025):
    H1  pooled d_act > 0   (Welch t, two families weighted equally)
    H2  pooled DiD   > 0   (only if H1 passes)
    H3  DiD > 0 in N and in S (t with n-1 df each, Holm 0.0125 / 0.025, only if H2 passes)
The extra arm `shallow_clear` never enters H1-H3.

`--mode pilot` reports invocation, output use, format errors and cost only, never a pass rate.
`--mode formal` first repeats the tag check of the runner and matches both `config.json` files against
the frozen files and the instance pool. It opens no hidden file until all 576 runs exist and none of
them still has to be repeated because of a transport or API error.
Only the Python standard library is used for the statistics.
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
import math
import random
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Callable, Iterable

REPO_ROOT = Path(__file__).resolve().parent
for _p in (REPO_ROOT, REPO_ROOT / "scripts"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import audit_invocation_v2 as inv  # noqa: E402
import run_rq2_v3_depth as rn  # noqa: E402
from audit_review_remediation import (  # noqa: E402
    _pass_under_convention,
    _percentile,
    _student_t_two_tail_p,
    _t_crit_95,
)
from benchmarks.gen_v3_depth import FROZEN_PATHS, TAG_NAME, assert_v3_depth_prereg_ready  # noqa: E402
from benchmarks.score import classify_failure, flatten, score_answer  # noqa: E402

SESOI_PP = 15.0
ALPHA_ONE_SIDED = 0.025
HOLM_LEVELS = (0.0125, 0.025)
PAIRS_PER_FAMILY = 32
EXPECTED_FORMAL_RECORDS = 576
MODELS: tuple[str, ...] = ("qwen4", "gemma4")
FAMILIES: tuple[str, ...] = ("N", "S")
PRIMARY_ARMS: tuple[str, ...] = ("shallow", "deep")
EXTRA_ARM = "shallow_clear"
INVARIANCE_M = 0.43 * 15.0
MIN_UNRESTRICTED_TARGETS = 3
BOOTSTRAP_B = 10000
BOOTSTRAP_SEED = 20261224
# Observed on one Colab G4 machine: 86.69 CU in 7 h 01 min (prereg/DEVIATIONS.md, section 7.23).
CU_PER_HOUR = 86.69 / (7 + 1 / 60)
# Pilot cost: a longer pause between two runs means the machine was not in use for the study.
IDLE_GAP_S = 600.0

S_KEY_TRAP = "trap_midnight_plus_offset"
N_KEY_TRAP = "trap_ignore_turn_restrictions"
N_IGNORE_VARIANTS = (N_KEY_TRAP, "valid_ignore_turn_restrictions")

N_SUBTYPES = ("budget_exhausted", "ignored_restrictions", "attempted_turn_logic_error",
              "global_or_overblock_bug", "global_edge_dijkstra_bug", "undetermined", "other")
S_SUBTYPES = ("budget_exhausted", "local_clock", "pep495_local_sub12", "naive_midnight",
              "wrong_service_date_utc", "hms_or_tz_error", "other")
# Earlier spring instances of these cities could be solved with plain local clock arithmetic.
SPRING_LOOPHOLE_CITIES = frozenset({"vienna", "berlin", "melbourne"})
S_SUBTYPE_NOTE = (
    "local_clock（当地钟面相加）只有在维也纳、柏林、墨尔本的春季题上能从答案认出来；"
    "在其余换时日题上（四城的秋季题和赫尔辛基的春季题），它与 naive_midnight（当地零点转 UTC 再加秒）答案相同，"
    "一律按后面几类归类"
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
    """t statistic, one-sided p (upper tail) and two-sided 95% CI; a zero SE is flagged, never hidden."""
    out: dict[str, Any] = {"estimate": estimate, "se": se, "df": df, **extra}
    if se <= 1e-15 or df is None:
        return {**out, "se": 0.0, "t": None, "p_one_sided": None, "ci95": [estimate, estimate],
                "flag": "degenerate_se_zero"}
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
    """A degenerate test has no p value and therefore never rejects."""
    return res["p_one_sided"] is not None and res["p_one_sided"] < level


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


def gated_tests(pairs: dict[str, list[dict[str, Any]]]) -> dict[str, Any]:
    col = {f: {k: [p[k] for p in pairs[f]] for k in ("act", "twin", "did")} for f in FAMILIES}
    h1 = welch_two_family_test(col["N"]["act"], col["S"]["act"])
    h2 = welch_two_family_test(col["N"]["did"], col["S"]["did"])
    h3 = {f: one_sample_t(col[f]["did"]) for f in FAMILIES}

    h1["status"] = "passed" if _rejects(h1, ALPHA_ONE_SIDED) else "not_passed"
    if h1["status"] == "passed":
        h2["status"] = "passed" if _rejects(h2, ALPHA_ONE_SIDED) else "not_passed"
    else:
        h2["status"] = "gated_not_tested"
    if h2["status"] == "passed":
        # Holm: an undefined p value sorts last, so the other family still faces the stricter level.
        order = sorted(FAMILIES, key=lambda f: (h3[f]["p_one_sided"] is None, h3[f]["p_one_sided"] or 0.0))
        still_open = True
        for level, f in zip(HOLM_LEVELS, order):
            still_open = still_open and _rejects(h3[f], level)
            h3[f]["holm_level"] = level
            h3[f]["status"] = "passed" if still_open else "not_passed"
    else:
        for f in FAMILIES:
            h3[f]["holm_level"] = None
            h3[f]["status"] = "gated_not_tested"
    flags = [name for name, r in (("H1", h1), ("H2", h2), ("H3_N", h3["N"]), ("H3_S", h3["S"])) if r["flag"]]
    return {"H1": h1, "H2": h2, "H3": h3, "degenerate_se_zero": flags}


# ---------------------------------------------------------------------------
# Conclusion table
# ---------------------------------------------------------------------------
CONCLUSIONS: dict[str, dict[str, str]] = {
    "h1_h2_both_families": {
        "result": "H1、H2 通过，H3 两族均通过",
        "may_write": "在 N 和 S 上，工具胜过浅版且优势特异性来自替模型执行关键规则（S 须注明针对 K_S 规范级文字）",
        "must_not_write": "所有任务、所有工具、或任何文字写法都如此",
    },
    "h1_h2_one_family": {
        "result": "H1、H2 通过，H3 仅一族通过",
        "may_write": "规则机制只在通过的那一族得到支持，另一族未检出，并报告其点估计与 95% 区间",
        "must_not_write": "“两族都成立”，或不加限定的“合并机制成立”",
    },
    "h1_h2_no_family": {
        "result": "H1、H2 通过，H3 两族均未通过",
        "may_write": "两族合起来看，有规则机制的证据，但不能归到具体哪一族",
        "must_not_write": "“在 N 上成立”或“在 S 上成立”",
    },
    "h1_only": {
        "result": "H1 通过，H2 未通过",
        "may_write": "更深的工具通过率更高，但未能把规则执行与工作量/实现复杂度剥离开",
        "must_not_write": "“证明优势来自执行关键规则”",
    },
    "h1_fail_upper_below_sesoi": {
        "result": "H1 未通过，95% 区间上限低于最小关注效应",
        "may_write": "在两族上，把关键规则移入工具带来的增量不足 15 点，原机制解释未获支持",
        "must_not_write": "“工具优势来自执行规则”",
    },
    "h1_fail_inconclusive": {
        "result": "H1 未通过，95% 区间上限不低于最小关注效应",
        "may_write": "证据不足，无法判断",
        "must_not_write": "“没有作用”",
    },
}


def select_conclusion(tests: dict[str, Any]) -> dict[str, Any]:
    h1, h2, h3 = tests["H1"], tests["H2"], tests["H3"]
    passed = [f for f in FAMILIES if h3[f]["status"] == "passed"]
    if h1["status"] != "passed":
        row = "h1_fail_upper_below_sesoi" if 100 * h1["ci95"][1] < SESOI_PP else "h1_fail_inconclusive"
    elif h2["status"] != "passed":
        row = "h1_only"
    else:
        row = {2: "h1_h2_both_families", 1: "h1_h2_one_family", 0: "h1_h2_no_family"}[len(passed)]
    small = [
        name for name, r in (("H2", h2), ("H3_N", h3["N"]), ("H3_S", h3["S"]))
        if r["status"] == "passed" and 100 * r["estimate"] < SESOI_PP
    ]
    return {
        "row": row, **CONCLUSIONS[row], "families_passed": passed, "sesoi_pp": SESOI_PP,
        "small_effect": small,
        "small_effect_note": "存在规则特异性作用，但幅度较小" if small else None,
    }


# ---------------------------------------------------------------------------
# Descriptive blocks
# ---------------------------------------------------------------------------
def _ci_only(d: list[float]) -> dict[str, Any]:
    if len(d) < 2:
        return {"n": len(d), "estimate": d[0] if d else None, "ci95": None}
    r = one_sample_t(d)
    return {"n": r["n"], "estimate": r["estimate"], "se": r["se"], "ci95": r["ci95"], "flag": r["flag"]}


def _rate(rows: list[dict[str, Any]], pred: Callable[[dict[str, Any]], bool]) -> dict[str, Any]:
    k = sum(1 for r in rows if pred(r))
    return {"k": k, "n": len(rows), "rate": k / len(rows) if rows else None}


def extra_arm_report(records: list[dict[str, Any]]) -> dict[str, Any]:
    """Descriptive only: three arms on the same S active instances plus the twin-referenced contrast."""
    s = [r for r in records if r["family"] == "S"]
    act = {(r["pair_id"], r["arm"], r["profile"]): float(strict_pass(r)) for r in s if r["role"] == "active"}
    twin = {(r["pair_id"], r["arm"], r["profile"]): float(strict_pass(r)) for r in s if r["role"] == "twin"}
    rows: dict[str, list[float]] = {"clear_minus_shallow": [], "deep_minus_clear": [], "deep_minus_clear_vs_twin": []}
    used: list[str] = []
    for pid in sorted({r["pair_id"] for r in s}):
        a = {arm: [act.get((pid, arm, m)) for m in MODELS] for arm in ("shallow", EXTRA_ARM, "deep")}
        t = {arm: [twin.get((pid, arm, m)) for m in MODELS] for arm in PRIMARY_ARMS}
        if any(v is None for vs in (*a.values(), *t.values()) for v in vs):
            continue
        used.append(pid)
        m = {k: _mean(v) for k, v in a.items()}
        rows["clear_minus_shallow"].append(m[EXTRA_ARM] - m["shallow"])
        rows["deep_minus_clear"].append(m["deep"] - m[EXTRA_ARM])
        rows["deep_minus_clear_vs_twin"].append(m["deep"] - m[EXTRA_ARM] - (_mean(t["deep"]) - _mean(t["shallow"])))
    sel = [r for r in s if r["role"] == "active" and r["pair_id"] in set(used)]
    return {
        "scope": "descriptive_only_not_in_any_test",
        "n_pairs": len(used),
        "pass_rate": {
            arm: {
                "both_models": _rate([r for r in sel if r["arm"] == arm], strict_pass),
                **{m: _rate([r for r in sel if r["arm"] == arm and r["profile"] == m], strict_pass) for m in MODELS},
            }
            for arm in ("shallow", EXTRA_ARM, "deep")
        },
        "contrasts": {k: _ci_only(v) for k, v in rows.items()},
        "reading": "设计里的附加组措辞表没有数值界限，不自动选行，由作者按点估计与区间判断",
    }


def token_ratio(records: list[dict[str, Any]]) -> dict[str, Any]:
    """Geometric-mean ratio of completion tokens, deep over shallow, same instance and model."""
    tok = {(r["profile"], r["case"], r["arm"]): r.get("completion_tokens") for r in primary_records(records)}
    meta = {r["case"]: (r["family"], r["role"]) for r in records}
    logs: dict[str, list[float]] = defaultdict(list)
    for (prof, case, arm), deep in tok.items():
        shallow = tok.get((prof, case, "shallow"))
        if arm == "deep" and deep and shallow:
            fam, role = meta[case]
            for key in (fam, f"{fam}/{role}", f"{fam}/{prof}"):
                logs[key].append(math.log(deep / shallow))
    return {k: {"n": len(v), "gmr": math.exp(_mean(v))} for k, v in sorted(logs.items())}


def sensitivity_report(records: list[dict[str, Any]], pairs: dict[str, list[dict[str, Any]]]) -> dict[str, Any]:
    def groups(ps: dict[str, list[dict[str, Any]]], k: str) -> list[list[float]]:
        return [[p[k] for p in ps[f]] for f in FAMILIES]

    ok_pairs = pair_differences(records, outcome=answer_ok)
    out: dict[str, Any] = {
        "exact_sign_flip_p_one_sided": {
            "act": exact_sign_flip_p(groups(pairs, "act")), "did": exact_sign_flip_p(groups(pairs, "did")),
            **{f"did_{f}": exact_sign_flip_p([[p["did"] for p in pairs[f]]]) for f in FAMILIES},
        },
        "pair_bootstrap_ci95": {
            "act": pair_bootstrap_ci(groups(pairs, "act")), "did": pair_bootstrap_ci(groups(pairs, "did")),
            **{f"did_{f}": pair_bootstrap_ci([[p["did"] for p in pairs[f]]]) for f in FAMILIES},
        },
        "answer_ok_only": {
            "act": welch_two_family_test(*groups(ok_pairs, "act")),
            "did": welch_two_family_test(*groups(ok_pairs, "did")),
        },
        "by_family": {f: {k: _ci_only([p[k] for p in pairs[f]]) for k in ("act", "twin", "did")} for f in FAMILIES},
        "by_model": {},
        "s_by_transition": {},
    }
    for m in MODELS:
        mp = pair_differences(records, models=(m,))
        out["by_model"][m] = {f: {k: _ci_only([p[k] for p in mp[f]]) for k in ("act", "twin", "did")} for f in FAMILIES}
    for kind in ("spring", "fallback"):
        ps = [p for p in pairs["S"] if p["dst_kind"] == kind]
        out["s_by_transition"][kind] = {k: _ci_only([p[k] for p in ps]) for k in ("act", "twin", "did")}
    return out


def text_reference(records: list[dict[str, Any]], repo_root: Path = REPO_ROOT) -> dict[str, Any]:
    """Text-rule pass rates of earlier studies on the same stratum, as a rough cross-batch reference."""
    out: dict[str, Any] = {
        "caveat": "跨批次对照：题目、时间和提示都不同，只能当近似；本实验没有文字臂，不计算占比。"
                  "旧的春季公交题有漏洞，用当地钟面时间相加也能答对，文字规则通过率偏高；"
                  "text_rules_earlier_without_spring_loophole 是去掉维也纳、柏林、墨尔本春季题之后的通过率",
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
# Trajectory reading
# ---------------------------------------------------------------------------
def executed_code(attempt_dir: Path) -> list[str]:
    """Python source that actually ran: inline snippets, executed scripts and modules they import."""
    scripts = {p.name: p.read_text(encoding="utf-8", errors="ignore") for p in sorted(attempt_dir.glob("*.py"))}
    written: dict[str, str] = {}
    blobs: list[str] = []
    ran: set[str] = set()
    for ev in inv._read_tool_exec_events(attempt_dir):
        clauses, heredocs, _ = inv.split_shell_clauses_v2(str(ev.get("command") or ""))
        for hd in heredocs:
            m = re.search(r">\s*['\"]?([^\s'\"<>]+\.py)\b", hd["header"])
            if m:
                written[Path(m.group(1)).name] = hd["body"]
        blobs.extend(inv._extract_inline_python_snippets(clauses, heredocs))
        for name in {*scripts, *written}:
            if any(inv._clause_executes_py_script(cl, name) for cl in clauses):
                ran.add(name)
                if name in written:
                    blobs.append(written[name])
    todo, seen = list(ran), set()
    while todo:
        name = todo.pop()
        if name in seen:
            continue
        seen.add(name)
        src = scripts.get(name, written.get(name, ""))
        blobs.append(src)
        for mod in re.findall(r"^\s*(?:from|import)\s+(\w+)", src, re.M):
            todo.extend(n for n in {*scripts, *written} if Path(n.split("__")[-1]).stem == mod)
    return list(dict.fromkeys(b for b in blobs if b.strip()))


def _code_names(src: str) -> list[str]:
    """String constants and attribute names of a snippet (comments and docstrings removed)."""
    clean = inv._strip_py_comments_and_docstrings(src)
    try:
        tree = ast.parse(clean)
    except SyntaxError:
        return re.findall(r"['\"]([^'\"\n]*)['\"]", clean) + re.findall(r"\.([A-Za-z_]\w*)", clean)
    names = [n.value for n in ast.walk(tree) if isinstance(n, ast.Constant) and isinstance(n.value, str)]
    return names + [n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute)]


def code_mentions(attempt_dir: Path, pattern: str) -> bool:
    """True if executed Python (or an awk clause) uses a name that matches `pattern`."""
    rx = re.compile(pattern)
    if any(rx.search(name) for blob in executed_code(attempt_dir) for name in _code_names(blob)):
        return True
    for ev in inv._read_tool_exec_events(attempt_dir):
        clauses, _, _ = inv.split_shell_clauses_v2(str(ev.get("command") or ""))
        if any(re.match(r"^(?:g?awk|mawk)\b", cl) and rx.search(cl) for cl in clauses):
            return True
    return False


DEEP_OUTPUT_PATTERN = {"N": r"turn_graph\.csv", "S": r"\b(?:origin_)?(?:iso|epoch)_utc\b"}
SHALLOW_OUTPUT_PATTERN = {
    "N": r"nodes\.csv|edges\.csv|restrictions_parsed|from_way|via_node|to_way|length_m|way_id",
    "S": r"stop_events|departures|gtfs_time|agency_timezone|service_date|(?:iso|epoch)_utc",
}


def deep_output_read(attempt_dir: Path, family: str) -> bool:
    return code_mentions(attempt_dir, DEEP_OUTPUT_PATTERN[family])


def shallow_format_errors(attempt_dir: Path, family: str, invocation: dict[str, Any]) -> dict[str, bool]:
    """Tool call that never completed, or a Python parse/key error on the tool's own output."""
    parse_error = False
    for ev in inv._read_tool_exec_events(attempt_dir):
        out = str(ev.get("output") or "")
        if "Traceback (most recent call last)" not in out:
            continue
        tail = out[out.index("Traceback (most recent call last)"):]
        if re.search(r"\b(?:KeyError|IndexError|ValueError|ParserError|UnicodeDecodeError)\b", tail) and re.search(
            SHALLOW_OUTPUT_PATTERN[family], tail
        ):
            parse_error = True
    return {
        "tool_never_completed": bool(invocation["command_matched"] and not invocation["tool_process_ok"]),
        "output_parse_error": parse_error,
    }


# ---------------------------------------------------------------------------
# Failure subtypes of the shallow arm (deterministic)
# ---------------------------------------------------------------------------
def _num(x: Any) -> float | None:
    return float(x) if isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(float(x)) else None


def classify_n_failure(
    *, role: str, termination: str, answer: dict[str, Any] | None, label: str,
    opened_restrictions: bool, parsed_osm_relations: bool, truth: dict[str, Any], variants: dict[str, Any],
    tol_m: float = 15.0,
) -> str:
    if termination != "final" or answer is None:
        return "budget_exhausted"
    if role == "twin":  # ignoring the restrictions cannot fail a twin
        return "global_edge_dijkstra_bug"
    if label == N_KEY_TRAP or not (opened_restrictions or parsed_osm_relations):
        return "ignored_restrictions"
    norel = next(variants[v]["values"] for v in N_IGNORE_VARIANTS if v in variants)
    unrestricted = {
        t for t, ref in truth.items()
        if _num(ref) is not None and _num(norel.get(t)) is not None and abs(ref - norel[t]) <= INVARIANCE_M
    }
    wrong = {t for t, ref in truth.items() if _num(answer.get(t)) is None or abs(answer[t] - ref) > tol_m + 1e-9}
    if not wrong:
        return "other"  # e.g. extra keys only
    if len(unrestricted) < MIN_UNRESTRICTED_TARGETS:
        return "undetermined"
    return "global_or_overblock_bug" if wrong & unrestricted else "attempted_turn_logic_error"


_SAFE_INSTANT = re.compile(
    r"astimezone\([^\n]*?utc|\.timestamp\(|localize\(|\bTimestamp\(|tz_convert\(|"
    r"tzinfo=\(*(?:\w+\.)*(?:utc\b|ZoneInfo\(['\"]UTC['\"]\)(?! if\b))",
    re.I,
)
_TWELVE_HOURS = re.compile(
    r"^(?:(?:\w+\.)*(?:timedelta|td|_td|TD)\((?:hours=12(?:\.0)?|minutes=720|seconds=(?:43200|12 \* 3600|12 \* 60 \* 60))\)"
    r"|43200(?:\.0)?|12 \* 3600|12 \* 60 \* 60)$"
)
_MINUS_TWELVE_HOURS = re.compile(
    r"\b(?:timedelta|td|_td|TD)\((?:hours=-12(?:\.0)?|minutes=-720|seconds=-(?:43200|12 \* 3600|12 \* 60 \* 60))\)"
)


def has_local_noon_minus_12h(src: str) -> bool:
    """True if code subtracts 12 h from a local-time noon that was not first converted to UTC.

    Python keeps the wall clock in same-zone datetime arithmetic, so this yields local midnight.
    Expressions are normalised with `ast.unparse`, names are replaced by their latest assignment,
    then matched with regular expressions. Epoch seconds, `pytz.localize` and pandas timestamps are
    not affected by the pitfall and are excluded.
    """
    try:
        tree = ast.parse(inv._strip_py_comments_and_docstrings(src))
    except SyntaxError:
        return any(
            re.search(r"(?:noon\w*|\b12\b[^\n]*)\)?\s*(?:-\s*(?:\w+\.)*timedelta\(\s*hours\s*=\s*"
                      r"|\+\s*(?:\w+\.)*timedelta\(\s*hours\s*=\s*-\s*)12", ln)
            and not _SAFE_INSTANT.search(ln) and not re.search(r"utc", ln, re.I)
            for ln in src.splitlines()
        )
    assigns: dict[str, list[tuple[int, ast.expr]]] = defaultdict(list)
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign):
            for t in node.targets:
                if isinstance(t, ast.Name):
                    assigns[t.id].append((node.lineno, node.value))

    def expand(expr: ast.expr, line: int, depth: int = 0) -> str:
        text = ast.unparse(expr)
        if depth >= 4:
            return text
        for name in {n.id for n in ast.walk(expr) if isinstance(n, ast.Name)}:
            prior = [(ln, v) for ln, v in assigns.get(name, []) if ln < line]
            if prior:
                ln, value = max(prior, key=lambda x: x[0])
                text = re.sub(rf"\b{re.escape(name)}\b", lambda _m, s=expand(value, ln, depth + 1): f"({s})", text)
        return text

    def is_12h(expr: ast.expr, line: int) -> bool:
        return bool(_TWELVE_HOURS.match(expand(expr, line).strip("()") if isinstance(expr, ast.Name) else ast.unparse(expr))
                    or _TWELVE_HOURS.match(re.sub(r"^\((.*)\)$", r"\1", expand(expr, line))))

    def local_noon(expr: ast.expr, line: int) -> bool:
        raw, full = ast.unparse(expr), expand(expr, line)
        if _SAFE_INSTANT.search(full):
            return False
        if raw == full and re.search(r"utc|epoch|\bts\b", raw, re.I):
            return False  # unresolved name that already claims to be UTC
        return bool(re.search(r"noon", raw, re.I) or re.search(r"noon|(?<![\w.])12(?![\w.])", full, re.I))

    for node in ast.walk(tree):
        if not isinstance(node, ast.BinOp):
            continue
        if isinstance(node.op, ast.Sub) and is_12h(node.right, node.lineno) and local_noon(node.left, node.lineno):
            if not re.fullmatch(r"[\d\s*.()+-]+", expand(node.left, node.lineno)):
                return True
        if isinstance(node.op, ast.Add) and local_noon(node.left, node.lineno):
            shift = expand(node.right, node.lineno)
            if _MINUS_TWELVE_HOURS.search(shift):
                return True
            if re.search(r"timedelta\(", shift) and re.search(r"- \(?(?:43200|12 \* 3600|(?:\w+\.)*timedelta\(hours=12\))", shift):
                return True
    return False


def requested_service_dates(attempt_dir: Path) -> set[str]:
    """Service dates expanded as full days: tool banner first, `--date` arguments as fallback."""
    from_banner: set[str] = set()
    from_args: set[str] = set()
    for ev in inv._read_tool_exec_events(attempt_dir):
        from_banner |= set(re.findall(r"GTFS_FEED feed=\S+ date=(\d{8}) \(prev=0\)", str(ev.get("output") or "")))
        for m in re.findall(r"--date[\s=,'\"]+((?:\d{8},?)+)", str(ev.get("command") or "")):
            from_args |= set(re.findall(r"\d{8}", m))
    for blob in executed_code(attempt_dir):
        for m in re.findall(r"--date[\s=,'\"]+((?:\d{8},?)+)", blob):
            from_args |= set(re.findall(r"\d{8}", m))
    return from_banner or from_args


def has_hms_or_tz_problem(src: str) -> bool:
    """`HH:MM:SS` parsed as a clock time (fails or wraps at 24:00:00)."""
    s = inv._strip_py_comments_and_docstrings(src)
    return bool(
        re.search(r"strptime\([^\n]*%H:%M:%S['\"]", s)
        or re.search(r"to_datetime\([^\n]*(?:gtfs_time|departure_time|%H:%M:%S['\"])", s)
        or re.search(r"\btime\.fromisoformat\(", s)
        or re.search(r"%\s*(?:24\b|86400\b)", s)
    )


_TZ_USE = re.compile(r"ZoneInfo|zoneinfo|pytz|astimezone|tz_localize|tz_convert|dateutil|utcoffset")


def classify_s_failure(
    *, role: str, termination: str, answer: dict[str, Any] | None, label: str, candidates: list[str],
    code: list[str], service_date: str, dates_requested: set[str], local_clock: dict[str, Any],
    naive_midnight: dict[str, Any],
) -> str:
    """`local_clock` and `naive_midnight` are the answers of these two wrong methods on this instance."""
    if termination != "final" or answer is None:
        return "budget_exhausted"
    if local_clock != naive_midnight and score_answer(
        {"answer": local_clock, "tolerance": {"type": "abs", "value": 0.1}}, answer
    )["pass"]:
        return "local_clock"
    # On a twin, noon minus 12 hours in local time is the correct instant.
    if role == "active" and any(has_local_noon_minus_12h(c) for c in code):
        return "pep495_local_sub12"
    if label == S_KEY_TRAP or S_KEY_TRAP in candidates:
        return "naive_midnight"
    if dates_requested and service_date not in dates_requested:
        return "wrong_service_date_utc"
    if any(has_hms_or_tz_problem(c) for c in code) or (code and not any(_TZ_USE.search(c) for c in code)):
        return "hms_or_tz_error"
    return "other"


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------
def expected_jobs(manifest: dict[str, Any], mode: str) -> list[dict[str, Any]]:
    return [
        {"profile": prof, "family": m["rq2_family"], "arm": arm, "case": m["case"], "pair_id": m["pair_id"],
         "role": m["role"], "city": m["city"], "dst_kind": m.get("dst_kind"), "service_date": m.get("service_date")}
        for prof in MODELS for m in manifest["instances"] for arm in rn.arms_for(m["rq2_family"], m["role"], mode)
    ]


def _attempt_dir(runs_root: Path, j: dict[str, Any]) -> Path:
    return runs_root / j["profile"] / j["family"] / j["arm"] / j["case"]


def load_manifest(instances_dir: Path, mode: str) -> dict[str, Any]:
    manifest = json.loads((instances_dir / "manifest.json").read_text(encoding="utf-8"))
    if manifest.get("mode") != f"v3_depth_{mode}":
        raise SystemExit(f"REFUSED: instances are {manifest.get('mode')!r}, not v3_depth_{mode}")
    return manifest


def runs_to_repeat(rows: Iterable[dict[str, Any]]) -> list[str]:
    """Runs that ended in a transport or API error and do not count as a result (see `run_rq2_v3_depth.is_settled`)."""
    return [f"{r['profile']}/{r['family']}/{r['arm']}/{r['case']} ({r['termination']})" for r in rows if not rn.is_settled(r)]


def assert_unblinding_allowed(n_found: int, to_repeat: list[str], *, allow_partial: bool) -> None:
    if allow_partial:
        return
    if n_found != EXPECTED_FORMAL_RECORDS:
        raise SystemExit(f"REFUSED: {n_found} of {EXPECTED_FORMAL_RECORDS} runs found; unblinding needs all of them")
    if to_repeat:
        raise SystemExit(f"REFUSED: {len(to_repeat)} runs ended in transport or API errors; start the runner again "
                         "to repeat them:\n" + "\n".join(to_repeat))


def check_run_provenance(instances_dir: Path, runs_root: Path) -> dict[str, Any]:
    """Refuse unless both models ran the frozen code on this instance pool; return what the report cites."""
    here = rn.collect_provenance()
    manifest_sha = hashlib.sha256((instances_dir / "manifest.json").read_bytes()).hexdigest()
    problems: list[str] = []
    config_sha: dict[str, str] = {}
    for m in MODELS:
        path = runs_root / m / "config.json"
        if not path.is_file():
            problems.append(f"{m}: config.json is missing")
            continue
        raw = path.read_bytes()
        config_sha[m] = hashlib.sha256(raw).hexdigest()
        cfg = json.loads(raw)
        want = {"mode": "v3_depth_formal_unscored", "profile": m, "instances_manifest_file_sha256": manifest_sha,
                "n_jobs": rn.EXPECTED_JOBS_PER_PROFILE["formal"], "model_override": None}
        problems += [f"{m}: {k} is {cfg.get(k, 'missing')!r}, expected {v!r}" for k, v in want.items()
                     if cfg.get(k, "missing") != v]
        if not rn.is_local_url(cfg.get("api_base_url") or ""):
            problems.append(f"{m}: api_base_url is {cfg.get('api_base_url', 'missing')!r}, not a local address")
        ran = cfg.get("provenance", {}).get("file_sha256", {})
        problems += [f"{m}: ran with a different {rel}" for rel in FROZEN_PATHS if ran.get(rel) != here["file_sha256"][rel]]
    if problems:
        raise SystemExit("REFUSED: the runs do not match the frozen study:\n" + "\n".join(problems))
    return {"git_head": here["git_head"], "tag": TAG_NAME, "instances_manifest_file_sha256": manifest_sha,
            "config_sha256": config_sha}


def score_attempt(instances_dir: Path, runs_root: Path, job: dict[str, Any]) -> dict[str, Any]:
    adir = _attempt_dir(runs_root, job)
    res = json.loads((adir / "result.json").read_text(encoding="utf-8"))
    hidden = instances_dir / job["case"] / "hidden"
    truth = json.loads((hidden / "truth.json").read_text(encoding="utf-8"))
    audit = json.loads((hidden / "audit.json").read_text(encoding="utf-8"))
    answer: dict[str, Any] | None
    try:
        answer = json.loads((adir / "answer.json").read_text(encoding="utf-8"))
        if not isinstance(answer, dict):
            answer = None
    except (OSError, ValueError):
        answer = None
    if answer is None:
        scored: dict[str, Any] = {"pass": False, "diagnosis_state": "no_valid_answer", "label": "no_valid_answer"}
    else:
        verdict = score_answer(truth, answer)
        scored = {**verdict, **classify_failure(flatten({str(k): v for k, v in answer.items()}), verdict, truth, audit)}
    call = inv.annotate_attempt_invocation_v2(adir, job["family"])
    rec = {
        **job,
        **{k: res.get(k) for k in ("termination", "attempt_errors", "seconds", "llm_turns", "completion_tokens",
                                   "prompt_tokens")},
        "pass": scored["pass"], "label": scored["label"], "diagnosis_state": scored["diagnosis_state"],
        "tool_called": call["command_matched"], "tool_completed": call["tool_process_ok"],
        "tool_output_used": call["downstream_consumed"],
        "deep_output_read": deep_output_read(adir, job["family"]) if job["arm"] == "deep" else None,
        "failure_subtype": None,
    }
    if job["arm"] in ("shallow", EXTRA_ARM):
        rec.update(shallow_format_errors(adir, job["family"], call))
        if job["family"] == "N":
            rec["opened_restrictions"] = code_mentions(adir, r"restrictions_parsed")
            rec["parsed_osm_relations"] = code_mentions(adir, r"\.osm\b") and code_mentions(adir, r"^restriction|^relation$")
        if not strict_pass(rec):
            if job["family"] == "N":
                rec["failure_subtype"] = classify_n_failure(
                    role=job["role"], termination=str(res.get("termination")), answer=answer, label=scored["label"],
                    opened_restrictions=rec["opened_restrictions"], parsed_osm_relations=rec["parsed_osm_relations"],
                    truth=truth["answer"], variants=audit["variants"],
                )
            else:
                rec["failure_subtype"] = classify_s_failure(
                    role=job["role"], termination=str(res.get("termination")), answer=answer, label=scored["label"],
                    candidates=scored.get("ambiguous_candidates") or [], code=executed_code(adir),
                    service_date=str(job["service_date"]), dates_requested=requested_service_dates(adir),
                    local_clock=json.loads((hidden / "local_clock.json").read_text(encoding="utf-8"))["values"],
                    naive_midnight=audit["variants"][S_KEY_TRAP]["values"],
                )
    return rec


# ---------------------------------------------------------------------------
# Reports
# ---------------------------------------------------------------------------
def _group(records: list[dict[str, Any]], keys: tuple[str, ...]) -> dict[str, list[dict[str, Any]]]:
    out: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in records:
        out["/".join(str(r[k]) for k in keys)].append(r)
    return dict(sorted(out.items()))


def mechanism_report(records: list[dict[str, Any]], manifest: dict[str, Any] | None) -> dict[str, Any]:
    shallow = [r for r in records if r["arm"] in ("shallow", EXTRA_ARM) and r.get("failure_subtype")]
    pairs = (manifest or {}).get("pairs", [])
    return {
        "invocation": {
            k: {"called": _rate(v, lambda r: bool(r.get("tool_called"))),
                "completed": _rate(v, lambda r: bool(r.get("tool_completed")))}
            for k, v in _group(records, ("family", "arm", "profile")).items()
        },
        "deep_output_read": {
            k: _rate(v, lambda r: bool(r.get("deep_output_read")))
            for k, v in _group([r for r in records if r["arm"] == "deep"], ("family", "profile")).items()
        },
        "shallow_failure_subtypes": {
            k: dict(sorted(Counter(r["failure_subtype"] for r in v).items()))
            for k, v in _group(shallow, ("family", "arm", "role")).items()
        },
        "s_failure_subtypes_by_transition": {
            k: dict(sorted(Counter(r["failure_subtype"] for r in v).items()))
            for k, v in _group([r for r in shallow if r["family"] == "S"], ("arm", "role", "dst_kind")).items()
        },
        "s_failure_subtype_note": S_SUBTYPE_NOTE,
        "completion_token_ratio_deep_over_shallow": token_ratio(records),
        "n_pair_median_distance_m": [
            {"pair_id": p["pair_id"], "city": p["city"], "active": p["median_distance_active_m"],
             "twin": p["median_distance_twin_m"], "ratio": p["median_distance_ratio"]}
            for p in pairs if p["family"] == "N"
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
        "pass_rate": {k: _rate(v, strict_pass) for k, v in _group(records, ("family", "role", "arm")).items()},
        "pass_rate_by_model": {
            k: _rate(v, strict_pass) for k, v in _group(records, ("family", "role", "arm", "profile")).items()
        },
        "tests": tests,
        "conclusion": select_conclusion(tests),
        "extra_arm": extra_arm_report(records),
        "sensitivity": sensitivity_report(records, pairs),
        "mechanism": mechanism_report(records, manifest),
        "text_reference": text_reference(records),
        "pairs": pairs,
    }


def formal_report(instances_dir: Path, runs_root: Path, *, allow_partial: bool = False) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """`allow_partial` exists for unit tests only and has no command-line switch."""
    if not allow_partial:
        assert_v3_depth_prereg_ready(True)
    manifest = load_manifest(instances_dir, "formal")
    provenance = None if allow_partial else check_run_provenance(instances_dir, runs_root)
    jobs = expected_jobs(manifest, "formal")
    found = [j for j in jobs if (_attempt_dir(runs_root, j) / "result.json").is_file()]
    ends = [{**json.loads((_attempt_dir(runs_root, j) / "result.json").read_text(encoding="utf-8")), **j} for j in found]
    assert_unblinding_allowed(len(found), runs_to_repeat(ends), allow_partial=allow_partial)
    records = [score_attempt(instances_dir, runs_root, j) for j in found]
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


def pilot_report(instances_dir: Path, runs_root: Path, *, cu_per_hour: float = CU_PER_HOUR) -> dict[str, Any]:
    """Process checks only. Opens neither `hidden/` nor `answer.json` and reports no outcome."""
    manifest = load_manifest(instances_dir, "pilot")
    rows: list[dict[str, Any]] = []
    to_repeat: list[str] = []
    spans: dict[str, list[tuple[float, float]]] = defaultdict(list)
    for j in expected_jobs(manifest, "pilot"):
        adir = _attempt_dir(runs_root, j)
        if not (adir / "result.json").is_file():
            continue
        res = json.loads((adir / "result.json").read_text(encoding="utf-8"))
        to_repeat += runs_to_repeat([{**res, **j}])
        call = inv.annotate_attempt_invocation_v2(adir, j["family"])
        row = {**j, "called": call["command_matched"], "seconds": float(res.get("seconds") or 0.0)}
        if j["arm"] == "deep":
            row["read"] = deep_output_read(adir, j["family"])
        else:
            row["errors"] = shallow_format_errors(adir, j["family"], call)
        if res.get("started_at") and res.get("finished_at"):
            spans[j["profile"]].append((float(res["started_at"]), float(res["finished_at"])))
        rows.append(row)
    busy = {p: busy_seconds(v) for p, v in spans.items()}
    hours = {p: s / 3600 for p, (s, _) in busy.items()}
    n_by = Counter(r["profile"] for r in rows)
    called = {k: _rate(v, lambda r: r["called"]) for k, v in _group(rows, ("arm", "family")).items()}
    return {
        "study": "tool_depth_v3_pilot",
        "n_runs": len(rows),
        "n_expected": len(expected_jobs(manifest, "pilot")),
        "runs_to_repeat": to_repeat,
        "invocation_rate": called,
        "invocation_rate_by_model": {
            k: _rate(v, lambda r: r["called"]) for k, v in _group(rows, ("arm", "family", "profile")).items()
        },
        "invocation_at_least_90pct": {k: v["rate"] >= 0.9 for k, v in called.items()},
        "deep_output_read_rate": {
            k: _rate(v, lambda r: r["read"]) for k, v in _group([r for r in rows if r["arm"] == "deep"], ("family",)).items()
        },
        "shallow_format_errors": {
            k: {e: sum(r["errors"][e] for r in v) for e in ("tool_never_completed", "output_parse_error")}
            for k, v in _group([r for r in rows if r["arm"] == "shallow"], ("family",)).items()
        },
        "seconds_per_run": {
            k: {"mean": _mean([r["seconds"] for r in v]), "max": max(r["seconds"] for r in v)}
            for k, v in _group(rows, ("profile", "arm", "family")).items()
        },
        "cu": {
            "cu_per_hour": cu_per_hour,
            "wall_hours": hours,
            "idle_gaps_removed_minutes": {p: [round(g / 60, 1) for g in gaps] for p, (_, gaps) in busy.items()},
            "cu_total": {p: h * cu_per_hour for p, h in hours.items()},
            "cu_per_run": {p: h * cu_per_hour / n_by[p] for p, h in hours.items()},
            "note": "按首次开始到末次结束的墙钟折算，不含开机和装模型；相邻两次任务之间超过 10 分钟的空档已扣除，"
                    "见 idle_gaps_removed_minutes",
        },
    }


def render_text(rep: dict[str, Any]) -> str:
    def pp(x: float) -> str:
        return f"{100 * x:+.2f}"

    lines = [f"记录 {rep['n_records']} 条，完整题对 {rep['n_pairs']}"]
    t = rep["tests"]
    for name, r in (("H1", t["H1"]), ("H2", t["H2"]), ("H3-N", t["H3"]["N"]), ("H3-S", t["H3"]["S"])):
        p = "未定义" if r["p_one_sided"] is None else f"{r['p_one_sided']:.4g}"
        lines.append(
            f"{name}: {pp(r['estimate'])} 点 [{pp(r['ci95'][0])}, {pp(r['ci95'][1])}]，单侧 p={p}，"
            f"{r['status']}{' ' + r['flag'] if r['flag'] else ''}"
        )
    c = rep["conclusion"]
    lines += [f"结论行：{c['result']}", f"可以写：{c['may_write']}", f"不可以写：{c['must_not_write']}"]
    if c["small_effect_note"]:
        lines.append(f"{c['small_effect_note']}（{', '.join(c['small_effect'])}）")
    return "\n".join(lines)


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Analyze the tool-depth study")
    ap.add_argument("--mode", choices=("pilot", "formal"), required=True)
    ap.add_argument("--instances-dir", required=True)
    ap.add_argument("--runs-root", required=True)
    ap.add_argument("--out", required=True, help="Report JSON path")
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
        if args.records_out:
            Path(args.records_out).write_text(json.dumps(records, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    Path(args.out).write_text(json.dumps(rep, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

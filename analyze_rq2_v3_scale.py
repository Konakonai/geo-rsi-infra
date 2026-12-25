#!/usr/bin/env python3
"""Third-model extension: unblinding and analysis. Runs once, after all 360 runs are settled.

Same guard as the runner (tag, digests, clean tree), plus the digest of `hidden/`. There is no option
to look at partial results. Strict pass, family-equal weights, stratified Welch t. The p-values are
approximate, so 0.025 is the nominal level, not a proven bound (`scripts/stress_v3_scale_tests.py`):

  S1  tool - text  > -7.5 points          initial alpha 0.020, passes it on to S3
  S2  output-token ratio tool / text < 1  initial alpha 0.005, passes it on to S1
  S3  text - baseline > 0                 initial alpha 0,     passes it on to S2

  python -B analyze_rq2_v3_scale.py --instances-dir <pool>
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any, Callable

REPO_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(REPO_ROOT))

from analyze_rq2_confirmatory import _strict_completion_tokens, bretz_graphical_holm  # noqa: E402
from run_rq2_v3_scale import (  # noqa: E402
    ARMS, DEFAULT_OUT, DEFAULT_POOL, EXPECTED_JOBS, FAMILIES, FROZEN_PATHS, MODEL, _lines, assert_prereg_ready, build_schedule,
    is_settled, load_anchor, logged_spend, pool_digest, prompt_digests, tag_commit)
from scripts.audit_review_remediation import (  # noqa: E402
    _pass_under_convention, _student_t_two_tail_p, _t_crit_95)

BASE, TEXT, TOOL = ARMS
MARGIN = 0.075
ALPHA = 0.025
WEIGHTS = {"S1": 0.8, "S2": 0.2, "S3": 0.0}
TRANSITIONS = {"S2": {"S1": 1.0}, "S1": {"S3": 1.0}, "S3": {"S2": 1.0}}
OLD_MODELS = ("qwen4", "gemma4")
CEILING = 0.90
OLD_MAX_OUTPUT_TOKENS = 12288  # cap per turn in the main experiment
PILOT_DEPLOYMENTS = ("deepseek-v4p1-flash-1017-placeholder-1113r01", "exos-dsv41-fe-placeholder-20261209rc2")
# Old spring transit cases of these cities can be solved with the wrong clock-time reading.
SPRING_LOOPHOLE_CITIES = ("vienna", "berlin", "melbourne")

Records = dict[str, dict[str, dict[str, dict[str, Any]]]]  # family -> arm -> case -> record


def stratified_t(values: dict[str, list[float]], *, null: float = 0.0, greater: bool = True) -> dict[str, Any]:
    """Mean of the family means against `null`, one-sided, with a two-sided 95% interval.

    A family without variance adds nothing to the standard error. With no variance in any family the
    test is decided by the sign of the difference.
    """
    k = len(values)
    means = {f: sum(v) / len(v) for f, v in values.items()}
    est = sum(means.values()) / k
    parts = {f: sum((x - means[f]) ** 2 for x in v) / (len(v) - 1) / len(v) / k**2 for f, v in values.items()}
    var = sum(parts.values())
    gap = (est - null) if greater else (null - est)
    if var < 1e-18:
        return {"est": est, "se": 0.0, "df": None, "t": None, "p": 0.0 if gap > 1e-12 else 1.0, "ci95": [est, est],
                "family_means": means}
    se = math.sqrt(var)
    df = var**2 / sum(p**2 / (len(values[f]) - 1) for f, p in parts.items())
    t = gap / se
    p = _student_t_two_tail_p(abs(t), df) / 2
    half = _t_crit_95(df) * se
    return {"est": est, "se": se, "df": df, "t": t, "p": p if t > 0 else 1 - p, "ci95": [est - half, est + half],
            "family_means": means}


def passed(rec: dict[str, Any]) -> int:
    return int(_pass_under_convention(rec, strict_itt=True))


def paired(rec: Records, a: str, b: str, value: Callable[[dict[str, Any]], float] = passed,
           keep: Callable[[str], bool] = lambda _c: True) -> dict[str, list[float]]:
    """Per family, `value(a) - value(b)` for every case, in case order."""
    out = {}
    for f, arms in rec.items():
        if set(arms[a]) != set(arms[b]):
            raise SystemExit(f"REFUSED: family {f} is not paired")
        out[f] = [value(arms[a][c]) - value(arms[b][c]) for c in sorted(arms[a]) if keep(c)]
    return out


def log_tokens(r: dict[str, Any]) -> float:
    return math.log(_strict_completion_tokens(r, cell=("", ""), arm=str(r.get("policy")), cid=str(r.get("case"))))


def ratio(x: dict[str, Any]) -> dict[str, Any]:
    return {"gmr": math.exp(x["est"]), "ci95": [math.exp(v) for v in x["ci95"]],
            "family_gmr": {f: math.exp(m) for f, m in x["family_means"].items()}}


def verdict(rejected: dict[str, bool]) -> dict[str, str]:
    """The pre-registered table: what may be written. As in the main experiment, "replicated" needs S3."""
    s1, s2, s3 = (rejected[h] for h in ("S1", "S2", "S3"))
    if s1 and s2 and s3:
        return {"row": "1", "text": "文字优于基线；工具相对文字的平均失分可排除达到 7.5 个百分点；输出 token 几何均值更低。原研究的结论获得复现"}
    if s1 and s2:
        return {"row": "2", "text": "工具相对文字的平均失分可排除达到 7.5 个百分点；输出 token 几何均值更低。"
                                    "没有确认文字优于基线，原研究的完整结论未获复现"}
    if s1:
        return {"row": "3", "text": "工具相对文字的平均失分可排除达到 7.5 个百分点；没有确认输出 token 更低，原研究的完整结论未获复现"
                                    + ("" if s3 else "；也没有确认文字优于基线")}
    if s2:
        return {"row": "4", "text": "输出 token 几何均值更低；不能排除工具平均少对 7.5 个百分点以上，原研究的完整结论未获复现"}
    return {"row": "5", "text": "两项都没有确认，按点估计与 95% 区间照实报告"}


def missing_usage(rec: Records) -> list[str]:
    """Tool and text runs in which the server left out the token count of at least one reply."""
    return sorted(f"{a}/{c}" for arms in rec.values() for a in (TOOL, TEXT) for c, r in arms[a].items() if r["usage_missing_turns"])


def primary(rec: Records, *, tokens_known: bool = True) -> dict[str, Any]:
    """S2 is not judged when token counts are missing: p = 1 keeps its weight where it is."""
    s1 = stratified_t(paired(rec, TOOL, TEXT), null=-MARGIN)
    s2: dict[str, Any] = {"p": 1.0, "not_judged": "token counts are missing"}
    if tokens_known:
        s2 = stratified_t(paired(rec, TOOL, TEXT, log_tokens), greater=False)
        s2.update({f"ratio_{k}": v for k, v in ratio(s2).items()})
    s3 = stratified_t(paired(rec, TEXT, BASE))
    holm = bretz_graphical_holm({"S1": s1["p"], "S2": s2["p"], "S3": s3["p"]}, alpha=ALPHA, weights=WEIGHTS,
                                transitions=TRANSITIONS)
    left = holm["steps"][-1]["updated_weights"] if holm["steps"] else WEIGHTS
    level = {h: holm["rejected_local_alpha"].get(h, ALPHA * left.get(h, 0.0)) for h in WEIGHTS}
    return {"S1": s1, "S2": s2, "S3": s3, "holm": holm, "level_used": level,
            "not_tested": [h for h, x in level.items() if x == 0.0], "verdict": verdict(holm["rejected_set"])}


def bounded_mean_p(values: dict[str, list[float]], null: float, low: float = -1.0) -> float:
    """Valid one-sided p for mean > null without a t approximation: independent cases, each value at least `low`.

    The pooled mean equals the mean of the family means only because all families have the same size.
    """
    if len({len(v) for v in values.values()}) != 1:
        raise ValueError("families differ in size")
    xs = [x for v in values.values() for x in v]
    es = [math.exp(sum(math.log1p(c / (null - low) * (x - null)) for x in xs)) for c in (0.25, 0.50, 0.75, 0.95)]
    return min(1.0, len(es) / sum(es))


def conservative_check(rec: Records) -> dict[str, Any]:
    """S1 and S3 with `bounded_mean_p`, gated on their own: S1 at 0.020, then S3 at the 0.020 it passes on.

    S2 has no natural bound, so nothing may be inherited from it here.
    """
    level = ALPHA * WEIGHTS["S1"]
    p1 = bounded_mean_p(paired(rec, TOOL, TEXT), -MARGIN)
    p3 = bounded_mean_p(paired(rec, TEXT, BASE), 0.0)
    return {"level": level, "S1": {"p": p1, "passed": p1 <= level}, "S3": {"p": p3, "passed": p1 <= level and p3 <= level}}


def changed(rec: Records, arm: str, when: Callable[[dict[str, Any]], bool], to: int) -> Records:
    """Copy in which the runs of `arm` that meet `when` count as passed (1) or failed (0)."""
    out = {f: dict(arms) for f, arms in rec.items()}
    for f in out:
        out[f][arm] = {c: ({**r, "pass": bool(to), "termination": "final"} if when(r) else r) for c, r in rec[f][arm].items()}
    return out


def sensitivity(rec: Records) -> dict[str, Any]:
    """S1 under other readings of the same runs. Descriptive: none of them replaces the main test."""
    def s1(r: Records, null: float = -MARGIN) -> dict[str, Any]:
        return stratified_t(paired(r, TOOL, TEXT), null=null)

    late = strict = rec
    for a in (TOOL, TEXT):
        late = changed(late, a, lambda r: r["termination"] == "final" and r["last_reply_s"] > 900, 0)
        strict = changed(strict, a, lambda r: r["earlier_attempts"] > 0, 0)
    return {
        "S1_margin_5_points": s1(rec, -0.05),
        "S1_last_reply_after_900_s_counts_as_failed": s1(late),
        "S1_repeated_runs_count_as_failed": s1(strict),
        "S1_text_timeouts_with_429_or_interface_error_count_as_passed": s1(changed(rec, TEXT, lambda r: (
            r["termination"] == "wall_timeout" and (r["n_429"] > 0 or bool(r["interface_error_after_limit"]))), 1)),
        "S1_without_one_city": {city: s1({f: {a: {c: r for c, r in arms[a].items() if r["city"] != city} for a in arms}
                                          for f, arms in rec.items()})
                                for city in sorted({r["city"] for arms in rec.values() for r in arms[TOOL].values()})},
        "conservative_check": conservative_check(rec),
        "tool_minus_base": stratified_t(paired(rec, TOOL, BASE)),
        "discordant_pairs": {f: {"tool_only": sum(x > 0 for x in v), "text_only": sum(x < 0 for x in v), "same": sum(x == 0 for x in v)}
                             for f, v in paired(rec, TOOL, TEXT).items()},
    }


def rates(rec: Records, arm: str) -> dict[str, float]:
    by_f = {f: sum(map(passed, arms[arm].values())) / len(arms[arm]) for f, arms in rec.items()}
    return {**by_f, "mean": sum(by_f.values()) / len(by_f)}


def describe(rec: Records, meta: dict[str, dict[str, Any]], old: dict[str, Records], requests: list[dict[str, Any]],
             attempts: list[dict[str, Any]], order: list[str]) -> dict[str, Any]:
    """Everything here is descriptive: no test, no correction."""
    out: dict[str, Any] = {"strict_pass": {a: rates(rec, a) for a in ARMS}}
    strata: dict[str, dict[str, list[int]]] = defaultdict(lambda: defaultdict(list))
    for f, arms in rec.items():
        for a in ARMS:
            for c, r in arms[a].items():
                strata[f"{f}/{meta[c]['stratum']}"][a].append(passed(r))
    out["strict_pass_by_stratum"] = {s: {a: f"{sum(v)}/{len(v)}" for a, v in d.items()} for s, d in sorted(strata.items())}
    out["runs"] = {}
    for a in ARMS:
        rs = [r for arms in rec.values() for r in arms[a].values()]
        n = len(rs)
        out["runs"][a] = {
            "terminations": dict(Counter(r["termination"] for r in rs)),
            "mean_output_tokens": sum(r["completion_tokens"] for r in rs) / n,
            "mean_reasoning_tokens": sum(r["reasoning_tokens"] for r in rs) / n,
            "mean_input_tokens": sum(r["prompt_tokens"] for r in rs) / n,
            "mean_turns": sum(r["llm_turns"] for r in rs) / n,
            "mean_seconds": sum(r["seconds"] for r in rs) / n,
            "mean_seconds_without_429_waits": sum(r["seconds"] - r["wait_429_s"] for r in rs) / n,
            "n_429": sum(r["n_429"] for r in rs),
            "runs_with_429": sum(r["n_429"] > 0 for r in rs),
            "seconds_waited_for_429": sum(r["wait_429_s"] for r in rs),
            "timeouts_with_429_wait": sum(r["termination"] == "wall_timeout" and r["n_429"] > 0 for r in rs),
            "timeouts_from_late_interface_errors": sum(bool(r["interface_error_after_limit"]) for r in rs),
            "final_with_last_reply_after_900_s": sum(r["termination"] == "final" and r["last_reply_s"] > 900 for r in rs),
            "repeated_runs": sum(r["earlier_attempts"] > 0 for r in rs),
        }
    out["tool_use_by_family"] = {
        f: {k: sum(bool(r.get(k)) for r in arms[TOOL].values()) / len(arms[TOOL])
            for k in ("invoked_active_tool", "active_tool_rc0", "used_tool_output_strict")} for f, arms in rec.items()}
    out["requests"] = {a: by_requests([q for q in requests if q["run"].split("/")[1] == a],
                                      sum(passed(r) for arms in rec.values() for r in arms[a].values())) for a in ARMS}
    ends: dict[str, Counter[str]] = defaultdict(Counter)
    for x in attempts:
        c = ends[x["run"].split("/")[1]]
        if x["event"] == "start":
            c["attempts"] += 1
            c["interrupted"] += 1  # taken back by the end line
        else:
            c["interrupted"] -= 1
            c[f"repeated after {x['termination']}"] += not x["settled"]
    out["attempts"] = {a: {k: v for k, v in ends[a].items() if v or k == "attempts"} for a in ARMS}
    diff = {c: passed(arms[TOOL][c]) - passed(arms[TEXT][c]) for arms in rec.values() for c in arms[TOOL]}
    out["tool_minus_text_by_dispatch_quarter"] = [
        {"cases": len(q), "mean": sum(diff[c] for c in q) / len(q)} for q in (order[i:i + 30] for i in range(0, len(order), 30))]
    seen = {q["deployment"] for q in requests if q["event"] == "ok"}
    out["deployments"] = {d: {"new": d not in PILOT_DEPLOYMENTS, **dict(zip(("first", "last"), (min(t), max(t)), strict=True))}
                          for d in sorted(seen) if (t := [q["t"] for q in requests if q.get("deployment") == d])}

    out["tool_minus_text_without_R"] = stratified_t(paired({f: rec[f] for f in ("N", "S")}, TOOL, TEXT))

    def no_loophole(c: str) -> bool:
        return not (meta[c].get("dst_kind") == "spring" and meta[c]["city"] in SPRING_LOOPHOLE_CITIES)

    out["tool_minus_text_without_spring_loophole"] = stratified_t(paired(rec, TOOL, TEXT, keep=no_loophole))
    out["text_minus_base_without_spring_loophole"] = stratified_t(paired(rec, TEXT, BASE, keep=no_loophole))
    out["old_tool_minus_text_without_spring_loophole"] = {
        m: stratified_t(paired(old[m], TOOL, TEXT, keep=no_loophole)) for m in OLD_MODELS}

    new = paired(rec, TOOL, TEXT)
    prev = {m: paired(old[m], TOOL, TEXT) for m in OLD_MODELS}
    out["tool_minus_text_versus_old_models"] = stratified_t(
        {f: [x - sum(prev[m][f][i] for m in OLD_MODELS) / len(OLD_MODELS) for i, x in enumerate(new[f])] for f in FAMILIES})
    out["old_models_strict_pass"] = {m: {a: rates(old[m], a) for a in ARMS} for m in OLD_MODELS}
    base = out["strict_pass"][BASE]
    out["wording"] = {
        "may_say_stronger_model_on_these_cases": all(base["mean"] > rates(old[m], BASE)["mean"] for m in OLD_MODELS),
        "families_at_ceiling": [f for f in FAMILIES if base[f] >= CEILING],
    }
    return out


def by_requests(qs: list[dict[str, Any]], n_passed: int) -> dict[str, Any]:
    """Volume and money of one arm over all attempts, repeated ones included."""
    ok = [q for q in qs if q["event"] == "ok"]
    known = [q["usage"] for q in ok if q["usage_ok"]]
    runs: dict[str, set[str]] = defaultdict(set)
    for q in ok:
        runs[q["run"]].add(q["deployment"])
    usd = sum(q.get("usd", 0.0) for q in qs)
    assumed = sum(q.get("usd_assumed", 0.0) for q in qs)
    return {
        "replies": len(ok), "replies_without_usage": len(ok) - len(known),
        "input_tokens": sum(u["prompt_tokens"] for u in known),
        "cached_tokens": sum(int((u.get("prompt_tokens_details") or {}).get("cached_tokens") or 0) for u in known),
        "output_tokens": sum(u["completion_tokens"] for u in known),
        "replies_over_old_output_cap": sum(u["completion_tokens"] > OLD_MAX_OUTPUT_TOKENS for u in known),
        "finish_reasons": dict(Counter(str(q["finish_reason"]) for q in ok)),
        "deployments": dict(Counter(q["deployment"] for q in ok)),
        "runs_with_two_deployments": sum(len(d) > 1 for d in runs.values()), "runs": len(runs),
        "usd": usd, "usd_assumed_for_unknown": assumed,
        "usd_per_strict_pass": (usd + assumed) / n_passed if n_passed else None,
    }


def load_old() -> dict[str, Records]:
    """Published records of the main experiment on the same 120 cases."""
    out: dict[str, Records] = {}
    for m in OLD_MODELS:
        out[m] = {}
        for f in FAMILIES:
            d = json.loads((REPO_ROOT / f"results/rq2_confirmatory/{m}/{f}/rq2_anchors_records.json").read_text(encoding="utf-8"))
            out[m][f] = {a: d[a] for a in ARMS}
    return out


def restrict(rec: Records, anchor: dict[str, list[str]]) -> Records:
    return {f: {a: {c: rec[f][a][c] for c in anchor[f]} for a in ARMS} for f in FAMILIES}


def require_complete(out_root: Path, anchor: dict[str, list[str]]) -> None:
    """Counts only. Which arms are missing is not said."""
    n = 0
    for fam, arm, cid in build_schedule(anchor):
        rf = out_root / fam / arm / cid / "result.json"
        n += rf.exists() and is_settled(json.loads(rf.read_text(encoding="utf-8")))
    if n != EXPECTED_JOBS:
        raise SystemExit(f"REFUSED: {n}/{EXPECTED_JOBS} runs are settled; nothing is scored before all of them are")


def require_same_config(out_root: Path, want: dict[str, str]) -> dict[str, Any]:
    cfg = json.loads((out_root / "config.json").read_text(encoding="utf-8"))
    ok = (cfg["model"] == MODEL and cfg["policy_sha256"] == prompt_digests() and cfg["pool_input_sha256"] == want["pool:input"]
          and cfg["schedule_sha256"] == want["schedule"] and cfg["sandbox"]["image_id"] == want["sandbox:image"]
          and cfg["frozen_sha256"] == {p: want[p] for p in FROZEN_PATHS})
    if not ok or cfg["release"]["commit"] != tag_commit():
        raise SystemExit("REFUSED: the runs were made with settings other than the pre-registered ones")
    first = min(q["t"] for q in _lines(out_root / "requests.jsonl"))
    if first <= datetime.fromisoformat(cfg["release"]["published_at"]).timestamp():
        raise SystemExit("REFUSED: the first request is older than the public Release")
    return cfg


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--instances-dir", type=Path, default=DEFAULT_POOL)
    ap.add_argument("--out-root", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--results-dir", type=Path, default=REPO_ROOT / "results/rq2_v3_scale")
    args = ap.parse_args(argv)
    want = assert_prereg_ready(True)
    anchor = load_anchor(args.instances_dir)
    cfg = require_same_config(args.out_root, want)
    require_complete(args.out_root, anchor)
    manifest = args.instances_dir / "manifest.json"
    if (pool_digest(args.instances_dir, anchor, "hidden") != want["pool:hidden"]
            or hashlib.sha256(manifest.read_bytes()).hexdigest() != want["benchmarks/rq2_rns_confirmatory/manifest.json"]):
        raise SystemExit("REFUSED: reference answers differ from the pre-registration")

    from rq2_runner import analyze_rq2  # scoring starts here

    rec: Records = {}
    for f in FAMILIES:
        analyze_rq2(args.instances_dir, args.out_root / f, list(ARMS), family=f)
        rec[f] = json.loads((args.out_root / f / "rq2_records.json").read_text(encoding="utf-8"))
    rec = restrict(rec, anchor)
    meta = {m["case"]: m for m in json.loads(manifest.read_text(encoding="utf-8"))["instances"]}
    log = args.out_root / "requests.jsonl"
    requests = _lines(log)
    report = {"study": "v3_scale", "model": MODEL, "git_head_of_runs": cfg["git_head"], "release": cfg["release"],
              "spent_usd_estimate": logged_spend(log),
              "period_utc_epoch": [min(q["t"] for q in requests), max(q["t"] for q in requests)],
              "runs_with_missing_usage": (gaps := missing_usage(rec)), "confirmatory": primary(rec, tokens_known=not gaps),
              "sensitivity": sensitivity(rec), "descriptive": describe(rec, meta, restrict_old(anchor), requests,
                                                              _lines(args.out_root / "attempts.jsonl"),
                                                              list(dict.fromkeys(c for _, _, c in build_schedule(anchor))))}
    args.results_dir.mkdir(parents=True, exist_ok=True)
    for f in FAMILIES:
        (args.results_dir / f"records_{f}.json").write_text(json.dumps(rec[f], indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    (args.results_dir / "report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(report["confirmatory"], indent=2, ensure_ascii=False))
    return 0


def restrict_old(anchor: dict[str, list[str]]) -> dict[str, Records]:
    return {m: restrict(r, anchor) for m, r in load_old().items()}


if __name__ == "__main__":
    raise SystemExit(main())

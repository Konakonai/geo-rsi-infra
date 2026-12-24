#!/usr/bin/env python3
"""How often do the t tests of the third-model extension reject a true null hypothesis in small samples?

The p-values are approximate, so 0.025 is a nominal level. Each row is a made-up world in which the null
hypothesis holds exactly; none of them estimates the error rate of this study. The one-sided worlds are
enumerated exactly, the others simulated (fixed seed). No key, no network, no case data.

  python -B scripts/stress_v3_scale_tests.py
"""

from __future__ import annotations

import itertools
import json
import math
import sys
from pathlib import Path

import numpy as np
from scipy.stats import t as student

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

import analyze_rq2_v3_scale as A  # noqa: E402
from run_rq2_v3_scale import DEFAULT_POOL, load_anchor  # noqa: E402

N, REPS, SEED = 40, 200_000, 20261227
LEVELS = {"S1": (0.020, 0.025), "S2": (0.005, 0.025), "S3": (0.025,)}


def p_values(x: np.ndarray, null: float) -> np.ndarray:
    """`x` is (repetition, family, case); the same formula as `A.stratified_t`, vectorised."""
    part = x.var(axis=2, ddof=1) / x.shape[2] / x.shape[1] ** 2
    var, gap = part.sum(axis=1), x.mean(axis=(1, 2)) - null
    with np.errstate(divide="ignore", invalid="ignore"):
        p = student.sf(gap / np.sqrt(var), var**2 / (part**2 / (x.shape[2] - 1)).sum(axis=1))
    return np.where(var < 1e-18, np.where(gap > 1e-12, 0.0, 1.0), p)


def one_sided(probs: tuple[float, ...], null: float, levels: tuple[float, ...]) -> list[float]:
    """Exact: in family f every case is -1 with probability probs[f], otherwise 0."""
    pmf = [[math.comb(N, k) * q**k * (1 - q) ** (N - k) for k in range(N + 1)] for q in probs]
    hit, cache = [0.0] * len(levels), {}
    for ks in itertools.product(*[range(N + 1) if q else (0,) for q in probs]):
        key = tuple(sorted(ks))
        if key not in cache:
            cache[key] = A.stratified_t({str(i): [-1.0] * k + [0.0] * (N - k) for i, k in enumerate(key)}, null=null)["p"]
        w = math.prod(pmf[f][k] for f, k in enumerate(ks))
        hit = [h + w * (cache[key] <= a) for h, a in zip(hit, levels, strict=True)]
    return hit


def three_point(rng: np.random.Generator, minus: tuple[float, ...], plus: tuple[float, ...], city_sd: float = 0.0) -> np.ndarray:
    """Case differences -1 / 0 / +1. With `city_sd` the ten cases of a city share a shift of the losing probability."""
    lo, hi = (np.array(v)[None, :, None] for v in (minus, plus))
    if city_sd:
        lo = lo + np.repeat(rng.choice([-city_sd, city_sd], size=(REPS, 3, 4)), N // 4, axis=2)
    u = rng.random((REPS, 3, N))
    return (u > 1 - hi).astype(np.float32) - (u < lo)


def conservative_rows(rng: np.random.Generator, old: dict[str, A.Records]) -> list[str]:
    """How coarse `A.conservative_check` is, and how often its S1 passes when the tool truly wins by 10 points."""
    level = A.ALPHA * A.WEIGHTS["S1"]
    p = lambda xs, null: A.bounded_mean_p({str(f): xs[f * N:(f + 1) * N] for f in range(3)}, null)  # noqa: E731
    losses = max(k for k in range(3 * N) if p([-1.0] * k + [0.0] * (3 * N - k), -A.MARGIN) <= level)
    wins = min(k for k in range(3 * N) if p([1.0] * k + [0.0] * (3 * N - k), 0.0) <= level)
    out = [f"保守复核，水准 {level:.3f}：S1 最多净输 {losses} 题，S3 至少净赢 {wins} 题"]
    for m in A.OLD_MODELS:  # win and loss shares of the older model, shifted equally in every family
        d = [np.array(v) for v in A.paired(old[m], A.TOOL, A.TEXT).values()]
        move = (0.10 - np.mean([v.mean() for v in d])) / 2
        x = three_point(rng, tuple(max((v < 0).mean() - move, 0.0) for v in d), tuple((v > 0).mean() + move for v in d))
        es = [np.exp(np.log1p(c / (1 - A.MARGIN) * (x + A.MARGIN)).sum(axis=(1, 2))) for c in (0.25, 0.50, 0.75, 0.95)]
        out.append(f"保守复核 S1，{m} 的输赢分布平移到平均 {100 * x.mean():.1f} 点：{100 * (4 / sum(es) <= level).mean():.0f}% 通过")
    return out


def main() -> None:
    rng = np.random.default_rng(SEED)
    rows = [("S1", "只有文字单赢或打平，三族各 7.5%", one_sided((0.075,) * 3, -A.MARGIN, LEVELS["S1"])),
            ("S1", "遥感定标完全打平，另两族各 11.25%", one_sided((0.0, 0.1125, 0.1125), -A.MARGIN, LEVELS["S1"]))]
    worlds = [
        ("S1", "两种单赢都有，三族相同（−20%、+12.5%）", (0.20,) * 3, (0.125,) * 3, 0.0),
        ("S1", "族间方向相反（−32.5、+10、0 点）", (0.40, 0.10, 0.15), (0.075, 0.20, 0.15), 0.0),
        ("S1", "文字单赢 8%、工具单赢 0.5%，三族相同", (0.08,) * 3, (0.005,) * 3, 0.0),
        ("S1", "族间方向相反，同城 10 题一起偏移 ±10 点", (0.40, 0.10, 0.15), (0.075, 0.20, 0.15), 0.10),
        ("S3", "少量不一致，各 2.5%", (0.025,) * 3, (0.025,) * 3, 0.0),
        ("S3", "遥感定标完全打平，另两族各 10%", (0.0, 0.10, 0.10), (0.0, 0.10, 0.10), 0.0),
    ]
    for h, name, lo, hi, sd in worlds:
        p = p_values(three_point(rng, lo, hi, sd), -A.MARGIN if h == "S1" else 0.0)
        rows.append((h, name, [float((p <= a).mean()) for a in LEVELS[h]]))
    # S2: the older models' own log token ratios, shifted so that the true mean of every family is zero.
    old = A.restrict_old(load_anchor(DEFAULT_POOL))
    for m in A.OLD_MODELS:
        d = A.paired(old[m], A.TOOL, A.TEXT, A.log_tokens)
        x = np.stack([rng.choice(np.array(v) - np.mean(v), size=(REPS, N)) for v in d.values()], axis=1)
        p = p_values(-x, 0.0)
        rows.append(("S2", f"{m} 的 token 比去掉平均差后重抽", [float((p <= a).mean()) for a in LEVELS["S2"]]))
    # The vectorised formula must agree with the one used in the analysis.
    x = three_point(rng, (0.2,) * 3, (0.125,) * 3)[:50].astype(float)
    ref = [A.stratified_t({str(f): list(v) for f, v in enumerate(r)}, null=-A.MARGIN)["p"] for r in x]
    assert np.allclose(p_values(x, -A.MARGIN), ref, atol=1e-9)
    for h, name, got in rows:
        print(f"| {h} | {name} | " + "、".join(f"水准 {a}：{100 * g:.2f}%" for a, g in zip(LEVELS[h], got, strict=True)) + " |")
    print("\n".join(conservative_rows(rng, old)))
    print(json.dumps({"repetitions": REPS, "largest_simulation_error_points": round(100 * math.sqrt(0.05 * 0.95 / REPS), 3)}))


if __name__ == "__main__":
    main()

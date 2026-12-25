#!/usr/bin/env python3
"""Exact error rates of the gated H1/H2 tests under joint distributions of (a, t) with zero interaction,
and the smallest observed mean at which the conservative check can pass. Needs numpy and scipy; synthetic only.

a, t: a pair's deep-minus-shallow difference on the active item and on the twin, averaged over two models.
32 independent pairs per family, two independent families with the same distribution, Welch t, one-sided 0.025.
"""
import numpy as np
from scipy import stats

N_PAIRS, ALPHA = 32, 0.025
ROWS = [
    ("(.5,0) 50%, (0,1) 25%, rest flat", [((.5, 0), .50), ((0, 1), .25)]),
    ("(.5,0) 75%, (-.5,1) 25%", [((.5, 0), .75), ((-.5, 1), .25)]),
    ("(.5,0) 6%, (0,1) 3%, rest flat", [((.5, 0), .06), ((0, 1), .03)]),
    ("(.5,0) 8%, (-1,1) 2%, rest flat", [((.5, 0), .08), ((-1, 1), .02)]),
]


def compositions(n, k):
    if k == 1:
        yield [n]
        return
    for x in range(n + 1):
        for rest in compositions(n - x, k - 1):
            yield [x, *rest]


def family(points):
    """Probability, and (mean, squared standard error) of a and of a - t, for every count vector."""
    points = list(points)
    rest = 1 - sum(p for _, p in points)
    if rest > 1e-12:
        points.append(((0., 0.), rest))
    c = np.array(list(compositions(N_PAIRS, len(points))))
    p, v = np.array([q for _, q in points]), np.array([x for x, _ in points], float)
    log_fact = np.concatenate([[0], np.cumsum(np.log(np.arange(1, N_PAIRS + 1)))])
    prob = np.exp(log_fact[N_PAIRS] - log_fact[c].sum(1) + (c * np.log(p)).sum(1))
    out = []
    for x in (v[:, 0], v[:, 0] - v[:, 1]):
        m = c @ x / N_PAIRS
        out.append((m, np.maximum((c @ x**2 - N_PAIRS * m**2) / (N_PAIRS - 1), 0) / N_PAIRS))
    return prob, out


def rejects(m, v):
    """Every combination of the two families; a zero pooled standard error never rejects."""
    est, s = (m[:, None] + m) / 2, v[:, None] + v
    se, den = np.sqrt(s) / 2, (v[:, None]**2 + v**2) / (N_PAIRS - 1)
    ok = se > 1e-12
    df = np.where(ok, s**2 / np.where(den > 0, den, 1), 1.)
    return ok & (stats.t.sf(np.where(ok, est / np.where(ok, se, 1), -np.inf), df) < ALPHA)


def conservative_p(x, low):
    x = np.asarray(x, float)
    return min(1, 1 / np.mean([np.prod(1 + lam / -low * x) for lam in (.25, .5, .75, .95)]))


if __name__ == "__main__":
    for name, pts in ROWS:
        prob, (a, i) = family(pts)
        w, h1, h2 = np.outer(prob, prob), rejects(*a), rejects(*i)
        gain = [100 * sum(q * x[j] for x, q in pts) for j in (0, 1)]
        print(f"{name:36s} true gain active {gain[0]:.0f}, twin {gain[1]:.0f} | H1 {100 * w[h1].sum():.2f}% | H1 and H2 {100 * w[h1 & h2].sum():.2f}%")
    for name, n, low, level in (("H1", 64, -1, .025), ("H2", 64, -2, .025), ("H3", 32, -2, .025), ("H3, Holm first", 32, -2, .0125)):
        k = next(k for k in range(n + 1) if conservative_p([.5] * k + [0] * (n - k), low) < level)
        print(f"conservative check, {name}: {n} pairs, level {level}, smallest passing mean {50 * k / n} points")

#!/usr/bin/env python3
"""Finite-sample stress test of the planned one-sided t tests (both v3 studies). Synthetic data only.

DEPTH: 2 families x 32 pairs; per pair the two-model mean of (deep - shallow). H1 active, H2 difference
in differences, H3 per family with Holm. Welch-Satterthwaite t; a zero standard error never rejects.
SCALE: 3 families x 40 tasks; S1 margin -0.075, S3 margin 0. Equal family weights, Satterthwaite df;
if no family varies, the sign of (estimate - margin) decides, as the draft says.
"""
import itertools, json, math, sys
import numpy as np
from scipy import stats

REPS = 1_000_000
RNG = np.random.default_rng(20261224)

def strat_p(means, variances, n, null=0.0, zero_rule="never"):
    """One-sided p for mean over families > null. means/variances: arrays (families, reps)."""
    k = means.shape[0]
    v = variances / n
    s = v.sum(0)
    est = means.mean(0) - null
    with np.errstate(divide="ignore", invalid="ignore"):
        p = stats.t.sf(est / (np.sqrt(s) / k), s**2 / (v**2 / (n - 1)).sum(0))
    zero = s <= 1e-15
    return np.where(zero, np.where((est > 1e-12) & (zero_rule == "sign"), 0.0, 1.0), p)

def draw(values, probs, n, reps=REPS):
    """Mean and variance of n draws from a discrete distribution, `reps` times."""
    c = RNG.multinomial(n, probs, size=reps)
    v = np.asarray(values, float)
    m = c @ v / n
    return m, np.maximum((c @ (v * v) - n * m * m) / (n - 1), 0.0)

def exact_trinomial(values, probs, n):
    v = np.asarray(values, float); rows = []
    for i in range(n + 1):
        for j in range(n + 1 - i):
            c = (i, j, n - i - j)
            if any(x and not p for x, p in zip(c, probs)): continue
            rows.append((*c, math.exp(math.lgamma(n + 1) - sum(math.lgamma(x + 1) for x in c)
                                      + sum(x * math.log(p) for x, p in zip(c, probs) if x))))
    t = np.array(rows); m = t[:, :3] @ v / n
    return m, np.maximum((t[:, :3] @ (v * v) - n * m * m) / (n - 1), 0.0), t[:, 3]

def exact_size(dists, n, levels, null=0.0, zero_rule="never"):
    parts = [exact_trinomial(*d, n) for d in dists]
    idx = np.meshgrid(*[np.arange(len(p[0])) for p in parts], indexing="ij")
    idx = [i.ravel() for i in idx]
    p = strat_p(np.array([q[0][i] for q, i in zip(parts, idx)]), np.array([q[1][i] for q, i in zip(parts, idx)]), n, null, zero_rule)
    w = np.prod([q[2][i] for q, i in zip(parts, idx)], axis=0)
    return {f"{a:.4g}": float((w * (p < a)).sum()) for a in levels}

def pair_cells(rates, rho, n=32, reps=200_000):
    """Strict passes for cells act/twin x shallow/deep x 2 models with a shared normal pair effect.
    rates: dict (role, depth, model) -> pass rate. Returns act, twin arrays (reps, n)."""
    z = RNG.standard_normal((reps, n)).astype(np.float32)
    out = {}
    for role in ("act", "twin"):
        d = 0
        for m in (0, 1):
            for depth, sgn in (("deep", 1), ("shallow", -1)):
                e = RNG.standard_normal((reps, n)).astype(np.float32)
                x = math.sqrt(rho) * z + math.sqrt(1 - rho) * e
                d = d + sgn * (x < stats.norm.ppf(rates[role, depth, m]))
        out[role] = d / 2
    return out["act"], out["twin"]

def depth_run(rN, rS, rho=0.3, reps=200_000):
    aN, tN = pair_cells(rN, rho, reps=reps); aS, tS = pair_cells(rS, rho, reps=reps)
    ms = lambda x: (x.mean(1), x.var(1, ddof=1))
    def pool(x, y):
        a, b = ms(x), ms(y); return strat_p(np.array([a[0], b[0]]), np.array([a[1], b[1]]), 32)
    h1, h2 = pool(aN, aS) < .025, pool(aN - tN, aS - tS) < .025
    pf = [strat_p(np.array([ms(a - t)[0]]), np.array([ms(a - t)[1]]), 32) for a, t in ((aN, tN), (aS, tS))]
    lo = np.minimum(*pf); hi = np.maximum(*pf); gate = h1 & h2 & (lo < .0125)
    h3N = gate & np.where(pf[0] <= pf[1], True, hi < .025); h3S = gate & np.where(pf[1] < pf[0], True, hi < .025)
    return dict(H1=h1.mean(), H2_alone=h2.mean(), H1_H2=(h1 & h2).mean(), H3N=h3N.mean(), H3S=h3S.mean(), any_H3=(h3N | h3S).mean())

def cells(shal_a, deep_a, shal_t, deep_t):
    """Rates per model given as pairs (model 0, model 1)."""
    return {("act", "shallow", m): shal_a[m] for m in (0, 1)} | {("act", "deep", m): deep_a[m] for m in (0, 1)} \
         | {("twin", "shallow", m): shal_t[m] for m in (0, 1)} | {("twin", "deep", m): deep_t[m] for m in (0, 1)}

def main():
    R = {}
    L = (0.02, 0.025)
    # ---------- SCALE ----------
    loss = lambda q: ((-1, 0, 1), (q, 1 - q, 0.0))
    def two(lossp, winp): return ((-1, 0, 1), (lossp, 1 - lossp - winp, winp))
    R["SCALE S1 only text wins, 7.5% per family (exact)"] = exact_size([loss(.075)] * 3, 40, L, -.075, "sign")
    R["SCALE S1 one family no difference, 11.25% in the others (exact)"] = exact_size([loss(0.0), loss(.1125), loss(.1125)], 40, L, -.075, "sign")
    def mc(dists, null, zero="sign", n=40):
        d = [draw(v, p, n) for v, p in dists]
        p = strat_p(np.array([x[0] for x in d]), np.array([x[1] for x in d]), n, null, zero)
        return {f"{a:.4g}": float((p < a).mean()) for a in L}
    R["SCALE S1 both directions, loss 17.5% win 10%"] = mc([two(.175, .10)] * 3, -.075)
    R["SCALE S1 both directions, loss 30% win 22.5%"] = mc([two(.30, .225)] * 3, -.075)
    R["SCALE S1 families disagree: -32.5, +5, +5"] = mc([two(.375, .05), two(.10, .15), two(.10, .15)], -.075)
    R["SCALE S3 baseline never wins against text ties (all zero) "] = mc([two(0., 0.)] * 3, 0.0)
    R["SCALE S3 both directions 10%/10%"] = mc([two(.10, .10)] * 3, 0.0)
    R["SCALE S3 both directions 3%/3%"] = mc([two(.03, .03)] * 3, 0.0)
    # ---------- DEPTH H1 ----------
    LB = (0.025,)
    R["DEPTH H1 +0.5 w.p. 20%, -1 w.p. 10% (exact)"] = exact_size([((.5, -1, 0), (.2, .1, .7))] * 2, 32, LB)
    R["DEPTH H1 +0.5 w.p. 20%, -0.5 w.p. 20% (exact)"] = exact_size([((.5, -.5, 0), (.2, .2, .6))] * 2, 32, LB)
    R["DEPTH H1 +1 w.p. 10%, -0.5 w.p. 20% (exact)"] = exact_size([((1, -.5, 0), (.1, .2, .7))] * 2, 32, LB)
    R["DEPTH H1 families opposite: N +0.5 w.p. 40%, S -0.5 w.p. 40% (exact)"] = exact_size(
        [((.5, -.5, 0), (.4, 0., .6)), ((.5, -.5, 0), (0., .4, .6))], 32, LB)
    # worst case over a grid of three-point distributions with mean zero, same in both families
    worst = (0, None)
    for a, b in itertools.product((.5, 1.), (.5, 1.)):
        for q in np.arange(.01, .61, .01):
            r = q * b / a
            if q + r > 1: continue
            s = exact_size([((a, -b, 0), (r, q, 1 - q - r))] * 2, 32, LB)["0.025"]
            if s > worst[0]: worst = (s, f"+{a} w.p. {r:.2f}, -{b} w.p. {q:.2f}")
    R["DEPTH H1 worst on grid"] = {"0.025": worst[0], "at": worst[1]}
    worst = (0, None)
    for q in np.arange(.01, .33, .01):  # per-family loss rate with no wins has mean -q, so only q = .075 is on the margin; add wins
        w = q - .075
        if w < -1e-9 or q + w > 1: continue
        s = mc([two(q, max(w, 0.))] * 3, -.075)["0.025"]
        if s > worst[0]: worst = (s, f"loss {q:.3f} win {max(w,0):.3f}")
    R["SCALE S1 worst on grid, equal families"] = {"0.025": worst[0], "at": worst[1]}
    # ---------- DEPTH H2/H3 and the whole gate, cell-level simulation ----------
    hi, lo = (.9, .9), (.5, .5)
    sc = {
        "no effect anywhere, all rates 60%": (cells(*[(.6, .6)] * 4), cells(*[(.6, .6)] * 4), 0.3),
        "no effect, near ceiling 95%": (cells(*[(.95, .95)] * 4), cells(*[(.95, .95)] * 4), 0.3),
        "no effect, near floor 5%": (cells(*[(.05, .05)] * 4), cells(*[(.05, .05)] * 4), 0.3),
        "same gain +25 on both kinds of task": (cells((.5, .5), (.75, .75), (.5, .5), (.75, .75)),) * 2 + (0.3,),
        "same gain +25, strong pair correlation 0.7": (cells((.5, .5), (.75, .75), (.5, .5), (.75, .75)),) * 2 + (0.7,),
        "same gain +10, twins near ceiling": (cells((.6, .6), (.7, .7), (.88, .88), (.98, .98)),) * 2 + (0.3,),
        "models disagree: +40 / -10 on both kinds": (cells((.4, .7), (.8, .6), (.4, .7), (.8, .6)),) * 2 + (0.3,),
        "gain only in N (+30/+5), S same gain +15": (cells((.4, .4), (.7, .7), (.7, .7), (.75, .75)), cells((.4, .4), (.55, .55), (.4, .4), (.55, .55)), 0.3),
        "gain only in S (+30/+5), N same gain +15": (cells((.4, .4), (.55, .55), (.4, .4), (.55, .55)), cells((.4, .4), (.7, .7), (.7, .7), (.75, .75)), 0.3),
        "opposite interactions N +15, S -15": (cells((.4, .4), (.7, .7), (.6, .6), (.75, .75)), cells((.4, .4), (.55, .55), (.45, .45), (.75, .75)), 0.3),
    }
    for k, (n_, s_, rho) in sc.items():
        R["DEPTH gate: " + k] = {a: round(float(b), 5) for a, b in depth_run(n_, s_, rho).items()}
    json.dump(R, open(sys.argv[1] if len(sys.argv) > 1 else "stress_test_v3.json", "w"), indent=1)
    for k, v in R.items(): print(k, "|", {a: (round(b, 5) if not isinstance(b, str) else b) for a, b in v.items()})

if __name__ == "__main__":
    main()

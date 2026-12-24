#!/usr/bin/env python3
"""Power of the (unchanged) tool-depth tests for a grid of true effects. Synthetic data only.
Pass rates follow power_sim_v02.py: road deep 0.96, twin shallow 0.91; transit deep 0.81, twin shallow 0.76.
rho = 0.3 is the correlation of the latent normal scores of the 8 runs of one pair (both models, both tools, both tasks)."""
import sys, pathlib, numpy as np
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import stress_test_v3 as st

def run(nd, sd, *, rho=0.3, gap=0.0, reps=100_000):
    """nd, sd: true difference in differences (points). gap: +/- shift of the shallow rate between the two models."""
    def fam(deep, twin, did):
        s = deep - (did / 100 + (deep - twin))
        return st.cells((s - gap, s + gap), (deep, deep), (twin, twin), (deep, deep))
    aN, tN = st.pair_cells(fam(.96, .91, nd), rho, reps=reps); aS, tS = st.pair_cells(fam(.81, .76, sd), rho, reps=reps)
    ms = lambda x: (x.mean(1), x.var(1, ddof=1))
    pool = lambda x, y: st.strat_p(np.array([ms(x)[0], ms(y)[0]]), np.array([ms(x)[1], ms(y)[1]]), 32)
    h1 = pool(aN, aS) < .025; h2 = h1 & (pool(aN - tN, aS - tS) < .025)
    p = [st.strat_p(np.array([ms(d)[0]]), np.array([ms(d)[1]]), 32) for d in (aN - tN, aS - tS)]
    lo, hi = np.minimum(*p), np.maximum(*p); any_ = h2 & (lo < .0125); both = any_ & (hi < .025)
    n = any_ & ((p[0] <= p[1]) | both); s = any_ & ((p[1] < p[0]) | both)
    return [x.mean() for x in (h1, h2, any_, both, n, s)]

def conservative(nd, sd, *, reps=100_000):
    """H1 and H1&H2 by the bounded-mean E-value (four fixed lambdas, equal weights), 64 independent pairs."""
    def fam(deep, twin, did):
        s = deep - (did / 100 + (deep - twin)); return st.cells((s, s), (deep, deep), (twin, twin), (deep, deep))
    aN, tN = st.pair_cells(fam(.96, .91, nd), .3, reps=reps); aS, tS = st.pair_cells(fam(.81, .76, sd), .3, reps=reps)
    def p(x, low):
        logs = np.stack([np.log1p(l / -low * x).sum(1) for l in (.25, .50, .75, .95)])
        return np.minimum(1, 1 / np.exp(logs).mean(0))
    h1 = p(np.concatenate([aN, aS], 1), -1) < .025
    h2 = h1 & (p(np.concatenate([aN - tN, aS - tS], 1), -2) < .025)
    return h1.mean(), h2.mean()

if __name__ == "__main__":
    print("N_did S_did rho gap | H1 H1&H2 H3>=1 H3both H3-N H3-S")
    for nd in (15, 23):
        for sd in (0, 10, 15, 25, 40):
            print(nd, sd, .3, 0, "|", *[f"{100*x:.1f}" for x in run(nd, sd)])
    for kw in (dict(rho=0.0), dict(rho=0.6), dict(gap=.15)):
        print(23, 15, kw, "|", *[f"{100*x:.1f}" for x in run(23, 15, **kw)])
    print("conservative check: N_did S_did | H1 H1&H2")
    for nd, sd in ((23, 40), (23, 25), (23, 15), (15, 15), (0, 0)):
        print(nd, sd, "|", *[f"{100*x:.1f}" for x in conservative(nd, sd)])

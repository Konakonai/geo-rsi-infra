"""Monte Carlo power & Type-I error simulation for Option A v0.2 (V3-Depth):
- n = 32 paired cases per family (N and S; 512 formal runs across 2 models x 2 arms)
- H1: pooled active (deep - shallow) > 0, one-sided Welch-Satterthwaite t at alpha = 0.025
- H2 (gated on H1): pooled paired DiD (d_active - d_twin) > 0, Welch-Satterthwaite t at alpha = 0.025
- H3 (gated on H2): per-family DiD > 0 (t_31 each), Holm across N & S at combined alpha = 0.025
"""
from __future__ import annotations

import math
import numpy as np
from scipy import stats


def welch_two_family_p(x1: np.ndarray, x2: np.ndarray) -> np.ndarray:
    n1, n2 = x1.shape[1], x2.shape[1]
    m = 0.5 * (x1.mean(1) + x2.mean(1))
    v1 = x1.var(1, ddof=1) / n1
    v2 = x2.var(1, ddof=1) / n2
    vsum = v1 + v2
    se = 0.5 * np.sqrt(vsum)
    num = vsum ** 2
    den = (v1 ** 2) / (n1 - 1) + (v2 ** 2) / (n2 - 1)
    df = np.where(den > 0, num / den, n1 + n2 - 2)
    t = np.where(se > 0, m / se, np.where(m > 0, np.inf, -np.inf))
    return stats.t.sf(t, df)


def one_family_p(x: np.ndarray) -> np.ndarray:
    n = x.shape[1]
    m = x.mean(1)
    se = np.sqrt(x.var(1, ddof=1) / n)
    t = np.where(se > 0, m / se, np.where(m > 0, np.inf, -np.inf))
    return stats.t.sf(t, n - 1)


def simulate(
    p_na_d: float, p_na_s: float, p_nt_d: float, p_nt_s: float,
    p_sa_d: float, p_sa_s: float, p_st_d: float, p_st_s: float,
    *, n: int = 32, rho: float = 0.3, n_sim: int = 20000, seed: int = 20261224,
) -> dict[str, float]:
    rng = np.random.default_rng(seed)

    def draw(pd_a: float, ps_a: float, pd_t: float, ps_t: float):
        z_item = rng.normal(size=(n_sim, n, 1))

        def b(p: float) -> np.ndarray:
            z = math.sqrt(rho) * z_item + math.sqrt(1.0 - rho) * rng.normal(size=(n_sim, n, 2))
            return (z < stats.norm.ppf(p)).astype(float)

        return (b(pd_a) - b(ps_a)).mean(2), (b(pd_t) - b(ps_t)).mean(2)

    dn_a, dn_t = draw(p_na_d, p_na_s, p_nt_d, p_nt_s)
    ds_a, ds_t = draw(p_sa_d, p_sa_s, p_st_d, p_st_s)
    did_n, did_s = dn_a - dn_t, ds_a - ds_t

    p_h1 = welch_two_family_p(dn_a, ds_a)
    p_h2 = welch_two_family_p(did_n, did_s)
    p_n = one_family_p(did_n)
    p_s = one_family_p(did_s)

    h1 = p_h1 < 0.025
    h2 = h1 & (p_h2 < 0.025)
    h3_any = h2 & (np.minimum(p_n, p_s) < 0.0125)
    h3_both = h3_any & (np.maximum(p_n, p_s) < 0.025)
    h3_n = h2 & ((p_n < 0.0125) | ((p_s < 0.0125) & (p_n < 0.025)))
    h3_s = h2 & ((p_s < 0.0125) | ((p_n < 0.0125) & (p_s < 0.025)))
    return {
        "h1": float(h1.mean()),
        "h1_h2": float(h2.mean()),
        "h3_any": float(h3_any.mean()),
        "h3_both": float(h3_both.mean()),
        "h3_n": float(h3_n.mean()),
        "h3_s": float(h3_s.mean()),
    }


if __name__ == "__main__":
    scenarios = [
        ("Null (0/0, tw 0/0)",                        0.85, 0.85, 0.85, 0.85, 0.75, 0.75, 0.75, 0.75),
        ("Workload-only null (act=tw=15pp)",          0.95, 0.80, 0.95, 0.80, 0.80, 0.65, 0.80, 0.65),
        ("N-only + S workload (N 30/5, S 15/15)",     0.96, 0.66, 0.96, 0.91, 0.81, 0.66, 0.81, 0.66),
        ("Strong (N 35/3 ->32, S 30/4 ->26)",         0.96, 0.61, 0.96, 0.93, 0.81, 0.51, 0.81, 0.77),
        ("Realistic-good (N 28/5 ->23, S 25/5 ->20)", 0.96, 0.68, 0.96, 0.91, 0.81, 0.56, 0.81, 0.76),
        ("Moderate (N 25/6 ->19, S 20/5 ->15)",       0.96, 0.71, 0.96, 0.90, 0.81, 0.61, 0.81, 0.76),
        ("Weak S (N 30/5 ->25, S 15/5 ->10)",         0.96, 0.66, 0.96, 0.91, 0.81, 0.66, 0.81, 0.76),
    ]
    print("n=32 pairs/fam (512 formal runs), rho=0.3, 20k sims:")
    for name, *args in scenarios:
        r = simulate(*args)
        print(
            f"  {name:44s} | H1={100*r['h1']:5.1f}% H1&H2={100*r['h1_h2']:5.1f}% "
            f"H3>=1={100*r['h3_any']:5.1f}% H3both={100*r['h3_both']:5.1f}% "
            f"(N={100*r['h3_n']:4.1f}% S={100*r['h3_s']:4.1f}%)"
        )

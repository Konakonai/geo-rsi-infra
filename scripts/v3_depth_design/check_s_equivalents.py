#!/usr/bin/env python3
"""Two routes that reach the right time origin without building local noon, checked on the new transit items.

usage: python -B check_s_equivalents.py <repo at d49df5c or later>   (needs check_s_items_v07.py beside it)
Burned seeds only, no model call. Diagnostic: neither route is part of the acceptance checks.
  floor_window_start: origin of D = window start floored to the hour in UTC; origin of D-1 = local midnight of the UTC
                      date of the window start. Works because origins fall on whole UTC hours and the window starts
                      32..56 min later (the old template, 15 min later, allowed it too).
  next_midnight_minus_24h: origin of any service day = local midnight of the next day, in UTC, minus 24 h.
"""
import collections, shutil, sys, tempfile
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import check_s_items_v07 as c

ROUTES = {
    "floor_window_start": lambda d, s, z, D, a, b: ((a.replace(minute=0, second=0) if d == D else c.midnight(a.date(), z)) + c.S(s), a, b),
    "next_midnight_minus_24h": lambda d, s, z, D, a, b: (c.midnight(d + c.DAY, z) - c.DAY + c.S(s), a, b),
}
c.ORIGINS.update(ROUTES); c.METHODS.update({k: (k, "both ends", "both ends", "D and D-1") for k in ROUTES})
c.must_fail = lambda role, base=c.must_fail: [m for m in base(role) if m not in ROUTES]
c.v.register_runtime_bands()
for years, n in (("v3_depth_offline", 40), ("v3_depth_formal", 32)):
    root = Path(tempfile.mkdtemp(prefix="s7e_")); occ = collections.Counter(); ok = collections.Counter()
    for i in range(1, n + 1):
        city = c.v.CITIES[(i - 1) % 4]
        k = len(c.g._discover_dst_dates(c.g.CITY_TZ[city], *c.v.YEAR_KEYS[years]))
        p = c.build_pair(root, i, 7200 + i, "rq2_confirmatory", occ[city] % k, c.v.YEAR_KEYS[years]); occ[city] += 1
        for role, it in p["items"].items():
            for m in ("rule", *ROUTES): ok[m, role] += it["answers"][m] == it["truth"]
    shutil.rmtree(root)
    print(c.v.YEAR_KEYS[years], {f"{m}/{r}": f"{x}/{n}" for (m, r), x in ok.items()})

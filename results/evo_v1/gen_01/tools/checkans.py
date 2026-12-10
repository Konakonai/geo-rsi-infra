#!/usr/bin/env python3
"""Audit an answer JSON: schema, key coverage, value sanity, rounding."""
import argparse, json, sys, warnings
warnings.filterwarnings("ignore")


def load_ids(path, layer=None, idcol=None):
    try:
        import geopandas as gpd
        gdf = gpd.read_file(path, layer=layer) if layer else gpd.read_file(path)
        if idcol and idcol in gdf.columns:
            return [str(x) for x in gdf[idcol]]
        return [str(x) for x in gdf.index]
    except Exception as e:
        print("id source unreadable:", e)
        return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("answer")
    ap.add_argument("--ids", default=None)
    ap.add_argument("--idcol", default=None)
    ap.add_argument("--min", dest="lo", type=float, default=None)
    ap.add_argument("--max", dest="hi", type=float, default=None)
    ap.add_argument("--max-nulls", type=float, default=1.0)
    ap.add_argument("--decimals", type=int, default=None)
    ap.add_argument("--expect", default=None, choices=["dict", "list"])
    a = ap.parse_args()
    issues = []
    try:
        d = json.load(open(a.answer))
    except Exception as e:
        print("FATAL: cannot parse JSON:", e); return 0
    if a.expect == "dict" and not isinstance(d, dict):
        issues.append("top level is %s, expected object" % type(d).__name__)
    if a.expect == "list" and not isinstance(d, list):
        issues.append("top level is %s, expected array" % type(d).__name__)
    if isinstance(d, list):
        keys = [str(x) for x in d]
        vals = {}
    elif isinstance(d, dict):
        keys = [str(k) for k in d.keys()]
        vals = d
    else:
        keys, vals = [], {}
    print("entries=%d" % len(keys))
    if len(set(keys)) != len(keys):
        issues.append("duplicate keys present")
    if a.ids:
        want = load_ids(a.ids, None, a.idcol)
        if want:
            ws, ks = set(want), set(keys)
            miss, extra = sorted(ws - ks), sorted(ks - ws)
            print("required=%d missing=%d extra=%d" % (len(ws), len(miss), len(extra)))
            if miss:
                issues.append("missing %d keys e.g. %s" % (len(miss), miss[:5]))
            if extra:
                issues.append("extra %d keys e.g. %s" % (len(extra), extra[:5]))
    nums = []
    nulls = 0
    for k in keys:
        v = vals.get(k) if isinstance(vals, dict) else None
        if v is None:
            nulls += 1
            continue
        if isinstance(v, bool) or not isinstance(v, (int, float)):
            issues.append("key %s non-numeric value %r" % (k, v))
            continue
        nums.append(float(v))
        if a.decimals is not None and round(float(v), a.decimals) != float(v):
            issues.append("key %s has more than %d decimals: %r" % (k, a.decimals, v))
    if nums:
        print("numeric=%d min=%.6g max=%.6g mean=%.6g" % (len(nums), min(nums), max(nums), sum(nums) / len(nums)))
        if a.lo is not None and min(nums) < a.lo:
            issues.append("min %.6g below allowed %.6g" % (min(nums), a.lo))
        if a.hi is not None and max(nums) > a.hi:
            issues.append("max %.6g above allowed %.6g" % (max(nums), a.hi))
    if keys:
        frac = nulls / float(len(keys))
        print("nulls=%d (%.1f%%)" % (nulls, 100 * frac))
        if frac > a.max_nulls:
            issues.append("null fraction %.3f exceeds %.3f" % (frac, a.max_nulls))
    print("ISSUES=%d" % len(issues))
    for s in issues[:20]:
        print("  -", s)
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except SystemExit:
        raise
    except Exception as e:
        print("checkans error:", type(e).__name__, e)
        sys.exit(0)
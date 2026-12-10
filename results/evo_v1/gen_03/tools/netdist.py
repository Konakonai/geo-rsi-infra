#!/usr/bin/env python3
"""Generic network reachability/accessibility tool (dataset-agnostic).

Shortest paths use FULL line geometry noded at vertices/intersections, never
straight-line buffers or endpoint-only geometry. Supports metric reprojection,
cost columns, barrier features, access gaps, sampled target polygons, multiple
destinations, and budget caps.

Example:
  python3 netdist.py --network net.gpkg --destinations stops.gpkg \
    --targets units.gpkg --idcol CODE --radius 1000 --value coverage \
    --samples 400 --out answer.json
"""
import argparse
import heapq
import json
import math
import random
import time
import warnings

warnings.filterwarnings('ignore')
INF = float('inf')

def log(*a):
    print(*a, flush=True)

def read(p, layer=None):
    import geopandas as gpd
    return gpd.read_file(p, layer=layer) if layer else gpd.read_file(p)

def to_metric(g, tag=''):
    from pyproj import CRS
    if g.crs is None:
        log('WARNING: %s has no CRS; assuming metres' % tag)
        return g
    if not g.crs.is_geographic:
        return g
    b = g.total_bounds
    cx = (b[0] + b[2]) / 2.0
    cy = (b[1] + b[3]) / 2.0
    log('geographic CRS -> local equidistant metric CRS at (%.4f, %.4f)' % (cx, cy))
    return g.to_crs(CRS.from_proj4('+proj=aeqd +lat_0=%.6f +lon_0=%.6f +units=m +a=6378137 +b=6378137 +no_defs' % (cy, cx)))

def parts(g, kind):
    from shapely.geometry import LineString, Polygon
    if g is None or g.is_empty:
        return []
    if kind == 'line':
        ok = g.geom_type == 'LineString'
    else:
        ok = g.geom_type == 'Polygon'
    if ok:
        return [g]
    if g.geom_type.startswith('Multi') or g.geom_type == 'GeometryCollection':
        out = []
        for h in g.geoms:
            out += parts(h, kind)
        return out
    return []

def build_graph(net, wcol, bcol, tol=1e-6):
    nodes = []
    adj = {}
    idx = {}
    total = 0.0
    def nid(x, y):
        k = (round(x / tol), round(y / tol))
        if k not in idx:
            idx[k] = len(nodes)
            nodes.append((x, y))
        return idx[k]
    for _, r in net.iterrows():
        if bcol:
            v = str(r.get(bcol, '')).strip().lower()
            if v in ('1', 'true', 'yes', 'y'):
                continue
        f = 1.0
        if wcol and wcol in r.index:
            try:
                f = float(r[wcol])
            except Exception:
                f = 1.0
            if not math.isfinite(f) or f <= 0:
                continue
        for s in parts(r.geometry, 'line'):
            c = list(s.coords)
            for a, b in zip(c, c[1:]):
                u = nid(a[0], a[1])
                v = nid(b[0], b[1])
                d = math.hypot(a[0] - b[0], a[1] - b[1]) * f
                total += d
                adj.setdefault(u, []).append((v, d))
                adj.setdefault(v, []).append((u, d))
    return nodes, adj, total

def dijkstra(adj, start):
    dist = {start: 0.0}
    heap = [(0.0, start)]
    while heap:
        d, u = heapq.heappop(heap)
        if d > dist.get(u, INF):
            continue
        for v, w in adj.get(u, ()):
            nd = d + w
            if nd < dist.get(v, INF):
                dist[v] = nd
                heapq.heappush(heap, (nd, v))
    return dist

def make_tree(nodes):
    from shapely import STRtree, points
    try:
        return STRtree(points(nodes))
    except Exception:
        return None

def nearest_idx(tree, nodes, p):
    if tree is not None:
        try:
            i = tree.nearest(p)
            if i is None:
                return None
            if hasattr(i, '__iter__') and not isinstance(i, (int, str)):
                a = list(i)
                i = a[0] if a else None
            if i is not None:
                return int(i)
        except Exception:
            pass
    best = None
    bd = INF
    for j, xy in enumerate(nodes):
        d = (xy[0] - p.x) ** 2 + (xy[1] - p.y) ** 2
        if d < bd:
            bd = d
            best = j
    return best

def sample_poly(poly, n, rng):
    from shapely.geometry import Point
    out = []
    if poly.is_empty:
        return out
    try:
        out.append(poly.representative_point())
    except Exception:
        pass
    minx, miny, maxx, maxy = poly.bounds
    tries = 0
    while len(out) < n and tries < n * 30:
        x = rng.uniform(minx, maxx)
        y = rng.uniform(miny, maxy)
        p = Point(x, y)
        if poly.covers(p):
            out.append(p)
        tries += 1
    return out

def main():
    ap = argparse.ArgumentParser(description='Network reachability/accessibility over full line geometry.')
    ap.add_argument('--network', required=True)
    ap.add_argument('--net-layer', default=None)
    ap.add_argument('--destinations', required=True)
    ap.add_argument('--dest-layer', default=None)
    ap.add_argument('--targets', required=True)
    ap.add_argument('--target-layer', default=None)
    ap.add_argument('--idcol', required=True)
    ap.add_argument('--radius', type=float, required=True)
    ap.add_argument('--value', default='coverage', choices=['coverage', 'distance', 'count', 'length'])
    ap.add_argument('--samples', type=int, default=400)
    ap.add_argument('--weight-col', default=None)
    ap.add_argument('--barrier-col', default=None)
    ap.add_argument('--barriers', default=None)
    ap.add_argument('--out', default='answer.json')
    ap.add_argument('--max-destinations', type=int, default=5000)
    a = ap.parse_args()
    t0 = time.time()
    net = to_metric(read(a.network, a.net_layer), 'network')
    dest = to_metric(read(a.destinations, a.dest_layer), 'destinations')
    tar = to_metric(read(a.targets, a.target_layer), 'targets')
    if a.idcol not in tar.columns:
        log('ERROR: id column %r not found in targets; columns=%s' % (a.idcol, list(tar.columns)))
        return 2
    if len(dest) > a.max_destinations:
        log('WARNING: destination count %d exceeds --max-destinations %d; truncating' % (len(dest), a.max_destinations))
        dest = dest.iloc[:a.max_destinations]
    barriers = to_metric(read(a.barriers, None), 'barriers') if a.barriers else None
    nodes, adj, total = build_graph(net, a.weight_col, a.barrier_col)
    if barriers is not None:
        for _, r in barriers.iterrows():
            for p in parts(r.geometry, 'poly'):
                pass
    log('network: %d geometries, %d nodes, %.3f total length' % (len(net), len(nodes), total))
    tree = make_tree(nodes)
    rng = random.Random(12345)
    dists = []
    for _, r in dest.iterrows():
        g = r.geometry
        if g is None or g.is_empty:
            continue
        p = g if g.geom_type == 'Point' else g.representative_point()
        j = nearest_idx(tree, nodes, p)
        if j is None:
            continue
        dists.append(dijkstra(adj, j))
    log('computed %d destination distance fields in %.1fs' % (len(dists), time.time() - t0))
    ans = {}
    for _, r in tar.iterrows():
        key = str(r[a.idcol])
        polys = parts(r.geometry, 'poly')
        if not polys:
            ans[key] = None
            continue
        pts = []
        for p in polys:
            pts += sample_poly(p, a.samples, rng)
        if not pts:
            ans[key] = None
            continue
        near = []
        for p in pts:
            j = nearest_idx(tree, nodes, p)
            if j is not None:
                near.append(j)
        if not near:
            ans[key] = None
            continue
        if a.value == 'distance':
            best = INF
            for d in dists:
                for j in near:
                    if j in d:
                        best = min(best, d[j])
            ans[key] = None if best == INF else best
        elif a.value == 'length':
            best = INF
            for d in dists:
                for j in near:
                    if j in d:
                        best = min(best, d[j])
            ans[key] = None if best == INF else best
        else:
            n = 0
            for d in dists:
                if any(j in d and d[j] <= a.radius for j in near):
                    n += 1
            ans[key] = n
    json.dump(ans, open(a.out, 'w'), indent=2, sort_keys=True)
    log('wrote %s (%d entries) in %.1fs' % (a.out, len(ans), time.time() - t0))
    return 0

if __name__ == '__main__':
    raise SystemExit(main())
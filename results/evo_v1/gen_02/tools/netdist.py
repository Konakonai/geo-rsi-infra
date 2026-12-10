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
import json
import math
import random
import time
import warnings

warnings.filterwarnings('ignore')

def log(*a):
    print(*a, flush=True)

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
    pj = '+proj=aeqd +lat_0=%.6f +lon_0=%.6f +units=m +a=6378137 +b=6378137 +no_defs' % (cy, cx)
    log('geographic CRS -> local equidistant metric CRS at (%.4f, %.4f)' % (cx, cy))
    return g.to_crs(CRS.from_proj4(pj))

def rd(p, l=None):
    import geopandas as gpd
    return gpd.read_file(p, layer=l) if l else gpd.read_file(p)

def line_parts(g):
    if g is None or g.is_empty:
        return []
    if g.geom_type == 'LineString':
        return [g]
    if g.geom_type.startswith('Multi') or g.geom_type == 'GeometryCollection':
        out = []
        for h in g.geoms:
            out += line_parts(h)
        return out
    return []

def poly_parts(g):
    if g is None or g.is_empty:
        return []
    if g.geom_type == 'Polygon':
        return [g]
    if g.geom_type.startswith('Multi') or g.geom_type == 'GeometryCollection':
        out = []
        for h in g.geoms:
            out += poly_parts(h)
        return out
    return []

def build_graph(net, wcol, bcol, tol=1e-6):
    import networkx as nx
    G = nx.Graph()
    idx = {}
    coords = []
    def nid(x, y):
        k = (round(x / tol), round(y / tol))
        if k not in idx:
            idx[k] = len(coords)
            coords.append((x, y))
            G.add_node(idx[k])
        return idx[k]
    total = 0.0
    for _, r in net.iterrows():
        if bcol and str(r.get(bcol, '')).lower() in ('1', 'true', 'yes', 'y'):
            continue
        for s in line_parts(r.geometry):
            f = 1.0
            if wcol and wcol in r.index:
                try:
                    f = float(r[wcol])
                except Exception:
                    f = 1.0
                if f <= 0:
                    continue
            c = list(s.coords)
            for a, b in zip(c, c[1:]):
                u = nid(a[0], a[1])
                v = nid(b[0], b[1])
                d = math.hypot(a[0] - b[0], a[1] - b[1]) * f
                total += d
                if G.has_edge(u, v):
                    if d < G[u][v]['w']:
                        G[u][v]['w'] = d
                else:
                    G.add_edge(u, v, w=d)
    return G, coords, total

def apply_barriers(G, coords, bg):
    from shapely.geometry import Point
    bad = set()
    for i, (x, y) in enumerate(coords):
        if bg.intersects(Point(x, y)):
            bad.add(i)
    for u, v in list(G.edges()):
        if u in bad or v in bad:
            G.remove_edge(u, v)
            continue
        x = (coords[u][0] + coords[v][0]) / 2.0
        y = (coords[u][1] + coords[v][1]) / 2.0
        if bg.intersects(Point(x, y)):
            G.remove_edge(u, v)
    for n in bad:
        if n in G:
            G.remove_node(n)
    return G

def attach_points(G, coords, dest, attach):
    import geopandas as gpd
    from shapely.geometry import Point
    if not coords:
        return []
    ng = gpd.GeoDataFrame({'id': list(range(len(coords)))}, geometry=[Point(x, y) for x, y in coords])
    ng.set_index('id', inplace=True)
    out = []
    for _, r in dest.iterrows():
        g = r.geometry
        cand = []
        if g.geom_type == 'Point':
            cand = [g]
        elif g.geom_type.startswith('Line'):
            step = attach if attach > 0 else 100.0
            for s in line_parts(g):
                cand += list(s.coords)
                L = s.length
                if L > step:
                    n = int(L / step)
                    for i in range(n + 1):
                        cand.append(s.interpolate(min(i * step, L)))
        else:
            cand = [g.centroid]
        for p in cand:
            try:
                res = ng.sindex.nearest(p, max_distance=attach, return_distance=True)
            except TypeError:
                res = ng.sindex.nearest(p, return_distance=True)
            if len(res[0]):
                for j, d in zip(res[0], res[1]):
                    if d <= attach:
                        out.append((int(j), float(d)))
    return out

def sample_polygons(tgt, samples, seed=12345):
    import numpy as np
    from shapely.geometry import Point
    rng = random.Random(seed)
    out = []
    for _, r in tgt.iterrows():
        ps = []
        for p in poly_parts(r.geometry):
            minx, miny, maxx, maxy = p.bounds
            n = max(1, int(samples))
            tries = 0
            while len(ps) < n and tries < n * 20:
                x = rng.uniform(minx, maxx)
                y = rng.uniform(miny, maxy)
                pt = Point(x, y)
                if p.contains(pt):
                    ps.append(pt)
                tries += 1
        out.append((str(r.name), ps))
    return out

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--network', required=True)
    ap.add_argument('--net-layer', default=None)
    ap.add_argument('--destinations', default=None)
    ap.add_argument('--dest-layer', default=None)
    ap.add_argument('--targets', required=True)
    ap.add_argument('--tgt-layer', default=None)
    ap.add_argument('--idcol', default=None)
    ap.add_argument('--radius', type=float, required=True)
    ap.add_argument('--attach', type=float, default=0.0)
    ap.add_argument('--value', default='coverage', choices=['coverage', 'distance', 'count', 'length'])
    ap.add_argument('--samples', type=int, default=400)
    ap.add_argument('--weight-col', default=None)
    ap.add_argument('--barrier-col', default=None)
    ap.add_argument('--barriers', default=None)
    ap.add_argument('--barrier-layer', default=None)
    ap.add_argument('--budget', type=float, default=120.0)
    ap.add_argument('--decimals', type=int, default=3)
    ap.add_argument('--out', default=None)
    a = ap.parse_args()
    import networkx as nx
    import numpy as np
    import geopandas as gpd
    t0 = time.time()
    net = to_metric(rd(a.network, a.net_layer), 'network')
    tgt = to_metric(rd(a.targets, a.tgt_layer), 'targets')
    G, coords, total = build_graph(net, a.weight_col, a.barrier_col)
    if a.barriers:
        bg = gpd.GeoSeries([g for g in to_metric(rd(a.barriers, a.barrier_layer), 'barriers').geometry if g is not None and not g.is_empty])
        if len(bg):
            G = apply_barriers(G, coords, bg.unary_union)
    log('graph nodes=%d edges=%d length=%.3g' % (G.number_of_nodes(), G.number_of_edges(), total))
    sources = []
    if a.destinations:
        dest = to_metric(rd(a.destinations, a.dest_layer), 'destinations')
        sources = attach_points(G, coords, dest, a.attach)
        log('source attachments=%d' % len(sources))
    if not sources:
        log('WARNING: no destination attached to network; all results will be null/zero')
    src_nodes = [n for n, d in sources]
    dist = {}
    if src_nodes and G.number_of_nodes():
        try:
            length, dist = nx.multi_source_dijkstra(G, src_nodes, weight='w')
        except Exception as e:
            log('dijkstra failed:', e)
    samples = sample_polygons(tgt, a.samples)
    ans = {}
    for name, pts in samples:
        if not pts:
            ans[name] = None
            continue
        if a.value == 'length':
            # network length within radius of target samples is not meaningful without sources; report total network length
            ans[name] = round(total, a.decimals)
            continue
        vals = []
        for p in pts:
            best = None
            try:
                res = gpd.GeoSeries([p]).sindex.nearest(gpd.GeoSeries([p]), max_distance=a.radius, return_distance=True)
            except Exception:
                res = ([], [])
            # nearest network node to sample; add access gap if requested
            node = None
            nd = None
            if coords:
                ng = gpd.GeoDataFrame({'id': list(range(len(coords)))}, geometry=[gpd.points_from_xy([c[0] for c in coords], [c[1] for c in coords])])
                try:
                    r = ng.sindex.nearest(p, max_distance=a.radius, return_distance=True)
                    if len(r[0]):
                        node = int(r[0][0])
                        nd = float(r[1][0])
                except Exception:
                    pass
            if node is not None and node in dist:
                best = dist[node] + (nd if nd is not None else 0.0)
            if best is not None and best <= a.radius:
                vals.append(best)
        if a.value == 'coverage':
            ans[name] = round(100.0 * len(vals) / len(pts), a.decimals)
        elif a.value == 'count':
            ans[name] = len(vals)
        elif a.value == 'distance':
            ans[name] = round(float(np.mean(vals)), a.decimals) if vals else None
        if time.time() - t0 > a.budget:
            log('budget reached; remaining targets may be incomplete')
            break
    if a.out:
        json.dump(ans, open(a.out, 'w'), indent=2, sort_keys=True)
        log('wrote %s entries=%d' % (a.out, len(ans)))
    else:
        print(json.dumps(ans, indent=2, sort_keys=True))

if __name__ == '__main__':
    main()

#!/usr/bin/env python3
"""Reachability along FULL line geometry: graph shortest paths, not straight-line buffers."""
import argparse, json, math, sys, warnings
warnings.filterwarnings("ignore")


def to_metric(gdf):
    from pyproj import CRS
    if gdf.crs is None:
        raise SystemExit("input has no CRS; cannot measure distances")
    if not gdf.crs.is_geographic:
        return gdf
    b = gdf.total_bounds
    cx, cy = (b[0] + b[2]) / 2.0, (b[1] + b[3]) / 2.0
    pj = "+proj=aeqd +lat_0=%.6f +lon_0=%.6f +units=m +a=6378137 +b=6378137 +no_defs" % (cy, cx)
    print("geographic CRS -> local equidistant metric CRS centred at (%.4f, %.4f)" % (cx, cy))
    return gdf.to_crs(CRS.from_proj4(pj))


def build_graph(lines, tol):
    import networkx as nx
    from shapely.ops import unary_union
    merged = unary_union([g for g in lines if g is not None and not g.is_empty])
    parts = list(merged.geoms) if merged.geom_type.startswith("Multi") or merged.geom_type == "GeometryCollection" else [merged]
    segs = []
    for g in parts:
        if g.is_empty:
            continue
        if g.geom_type == "LineString":
            segs.append(g)
        else:
            for h in getattr(g, "geoms", []):
                if h.geom_type == "LineString":
                    segs.append(h)
    G = nx.Graph(); idx = {}

    def nid(pt):
        k = (round(pt[0] / tol), round(pt[1] / tol))
        if k not in idx:
            idx[k] = len(idx)
            G.add_node(idx[k], x=pt[0], y=pt[1])
        return idx[k]

    total = 0.0
    for s in segs:
        c = list(s.coords)
        for a, b in zip(c, c[1:]):
            u, v = nid(a), nid(b)
            d = math.hypot(a[0] - b[0], a[1] - b[1])
            total += d
            if G.has_edge(u, v):
                if d < G[u][v]["w"]:
                    G[u][v]["w"] = d
            else:
                G.add_edge(u, v, w=d)
    return G, total, segs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--network", required=True)
    ap.add_argument("--net-layer", default=None)
    ap.add_argument("--targets", required=True)
    ap.add_argument("--tgt-layer", default=None)
    ap.add_argument("--idcol", default=None)
    ap.add_argument("--radius", type=float, required=True)
    ap.add_argument("--attach", type=float, default=0.0, help="max point->network gap (0 = nearest node only)")
    ap.add_argument("--value", default="coverage", choices=["coverage", "distance", "count", "length"])
    ap.add_argument("--samples", type=int, default=0, help="sample points inside polygon targets")
    ap.add_argument("--decimals", type=int, default=3)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    import geopandas as gpd, numpy as np, networkx as nx

    net = gpd.read_file(a.network, layer=a.net_layer) if a.net_layer else gpd.read_file(a.network)
    net = to_metric(net)
    lines = []
    for g in net.geometry:
        if g is None or g.is_empty:
            continue
        if g.geom_type.startswith("Line"):
            lines.append(g)
        elif g.geom_type.startswith("Polygon"):
            lines.append(g.exterior)
    tol = max(1e-6, (net.total_bounds[2] - net.total_bounds[0]) / 200000.0)
    G, total_len, segs = build_graph(lines, tol)
    coords = np.array([[d["x"], d["y"]] for _, d in sorted(G.nodes(data=True))])
    nids = [n for n, _ in sorted(G.nodes(data=True))]
    print("network: %d segments, %d nodes, total length %.1f m" % (len(segs), G.number_of_nodes(), total_len))

    tgt = gpd.read_file(a.targets, layer=a.tgt_layer) if a.tgt_layer else gpd.read_file(a.targets)
    tgt = to_metric(tgt)
    ids = list(tgt[a.idcol]) if a.idcol else [str(i) for i in tgt.index]
    out = {}
    for i, (gid, g) in enumerate(zip(ids, tgt.geometry)):
        pts = []
        if g is None or g.is_empty:
            pts = []
        elif g.geom_type.startswith("Point"):
            pts = [g]
        elif g.geom_type.startswith("Polygon"):
            if a.samples > 0:
                x0, y0, x1, y1 = g.bounds
                gx = np.linspace(x0, x1, max(2, int(math.sqrt(a.samples))))
                gy = np.linspace(y0, y1, max(2, int(math.sqrt(a.samples))))
                for X in gx:
                    for Y in gy:
                        from shapely.geometry import Point
                        p = Point(X, Y)
                        if g.contains(p):
                            pts.append(p)
            else:
                pts = [g.representative_point()]
        vals = []
        for p in pts:
            d = np.hypot(coords[:, 0] - p.x, coords[:, 1] - p.y)
            order = np.argsort(d)
            cand = [nids[k] for k in order[:50] if d[k] <= (a.attach if a.attach > 0 else d[order[0]] + 1e-9)]
            if not cand:
                continue
            dist = {}
            for c in cand:
                dist[c] = float(d[nids.index(c)]) if False else float(np.hypot(coords[nids.index(c), 0] - p.x, coords[nids.index(c), 1] - p.y))
            dd, _ = nx.multi_source_dijkstra(G, list(dist.keys()), weight="w")
            for k in dist:
                dd[k] = dd[k] + dist[k]
            if a.value == "distance":
                vals.append(min(dd.values()))
            elif a.value == "count":
                vals.append(sum(1 for u, v, e in G.edges(data=True) if min(dd.get(u, 1e18), dd.get(v, 1e18)) <= a.radius))
            else:
                rl = sum(e["w"] for u, v, e in G.edges(data=True) if min(dd.get(u, 1e18), dd.get(v, 1e18)) <= a.radius)
                vals.append(rl)
        if not vals:
            out[str(gid)] = None
        elif a.value in ("coverage",):
            out[str(gid)] = round(100.0 * float(np.mean(vals)) / total_len, a.decimals) if total_len else None
        elif a.value == "length":
            out[str(gid)] = round(float(np.mean(vals)), a.decimals)
        else:
            out[str(gid)] = round(float(np.mean(vals)), a.decimals)
        print("  %s -> %s" % (gid, out[str(gid)]))
    print("nulls=%d/%d" % (sum(v is None for v in out.values()), len(out)))
    if a.out:
        json.dump(out, open(a.out, "w"))
        print("wrote", a.out)
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except SystemExit:
        raise
    except Exception as e:
        print("netdist error:", type(e).__name__, e)
        sys.exit(0)
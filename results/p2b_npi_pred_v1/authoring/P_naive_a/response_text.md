```python
import json
import re
from pathlib import Path

import geopandas as gpd
import numpy as np
import rasterio
import shapely
from pyproj import Transformer
from rasterio.warp import transform_bounds
from rasterio.windows import Window, from_bounds


def discover_inputs(prompt_text: str, data_dir: Path):
    tifs = sorted(list(data_dir.glob("*.tif")) + list(data_dir.glob("*.tiff")))
    pop_path = grid_path = None

    m_map = re.search(
        r"Map\s+`?([^\s`]+\.tiff?)`?\s+onto.*?defined by\s+`?([^\s`]+\.tiff?)`?",
        prompt_text,
        re.I | re.S,
    )
    if m_map:
        p1, p2 = Path(m_map.group(1)), Path(m_map.group(2))
        if p1.exists():
            pop_path = p1
        if p2.exists():
            grid_path = p2

    if pop_path is None:
        pop_path = next((p for p in tifs if "pop" in p.name.lower()), None)
    if grid_path is None:
        grid_path = next(
            (p for p in tifs if p != pop_path and any(k in p.name.lower() for k in ("grid", "target"))),
            None,
        )
    remaining = [p for p in tifs if p not in (pop_path, grid_path)]
    if pop_path is None and remaining:
        pop_path = remaining.pop(0)
    if grid_path is None and remaining:
        grid_path = remaining.pop(0)

    zones_path = None
    m_vec = re.search(r"`?(data/[^\s`]+\.(?:geojson|gpkg|shp|json))`?", prompt_text, re.I)
    if m_vec and Path(m_vec.group(1)).exists():
        zones_path = Path(m_vec.group(1))
    if zones_path is None:
        for ext in ("*.geojson", "*.gpkg", "*.shp"):
            found = sorted(data_dir.glob(ext))
            if found:
                zones_path = found[0]
                break

    return pop_path, grid_path, zones_path


def parse_parameters(prompt_text: str, zones: gpd.GeoDataFrame):
    op, threshold = ">=", 400.0
    m_thr = re.search(
        r"high_density_pop.*?(>=|>)\s*([0-9]+(?:,[0-9]{3})*(?:\.[0-9]+)?)",
        prompt_text,
        re.I | re.S,
    ) or re.search(
        r"(>=|>)\s*([0-9]+(?:,[0-9]{3})*(?:\.[0-9]+)?)\s*`?\s*residents",
        prompt_text,
        re.I,
    )
    if m_thr:
        op = m_thr.group(1)
        threshold = float(m_thr.group(2).replace(",", ""))

    zone_col = None
    for pat in (
        r"For each\s+`?([A-Za-z0-9_]+)`?",
        r"reporting zones\s*\(`?([A-Za-z0-9_]+)`?\)",
    ):
        m_col = re.search(pat, prompt_text, re.I)
        if m_col and m_col.group(1) in zones.columns:
            zone_col = m_col.group(1)
            break
    if zone_col is None:
        non_geom = [c for c in zones.columns if c != zones.geometry.name]
        zone_col = next(
            (c for c in non_geom if "zone" in c.lower() or "id" in c.lower()),
            non_geom[0],
        )

    return zone_col, op, threshold


def conservative_regrid(pop_path: Path, dst_crs, dst_transform, dst_h: int, dst_w: int, dst_bounds):
    out = np.zeros((dst_h, dst_w), dtype=np.float64)

    with rasterio.open(pop_path) as src:
        src_crs = src.crs
        src_nodata = src.nodata
        bounds_in_src = (
            transform_bounds(dst_crs, src_crs, *dst_bounds, densify_pts=21)
            if src_crs != dst_crs
            else dst_bounds
        )
        win = from_bounds(*bounds_in_src, transform=src.transform)
        c_start, c_stop = sorted((win.col_off, win.col_off + win.width))
        r_start, r_stop = sorted((win.row_off, win.row_off + win.height))
        col_off = max(0, int(np.floor(c_start)) - 2)
        row_off = max(0, int(np.floor(r_start)) - 2)
        col_end = min(src.width, int(np.ceil(c_stop)) + 2)
        row_end = min(src.height, int(np.ceil(r_stop)) + 2)
        if col_end <= col_off or row_end <= row_off:
            return out

        read_win = Window(col_off, row_off, col_end - col_off, row_end - row_off)
        pop = src.read(1, window=read_win).astype(np.float64)
        src_transform = src.window_transform(read_win)

    valid = np.isfinite(pop) & (pop > 0)
    if src_nodata is not None and np.isfinite(src_nodata):
        valid &= pop != src_nodata

    rr, cc = np.nonzero(valid)
    if rr.size == 0:
        return out

    h, w = pop.shape
    cg, rg = np.meshgrid(np.arange(w + 1, dtype=np.float64), np.arange(h + 1, dtype=np.float64))
    xs = src_transform.a * cg + src_transform.b * rg + src_transform.c
    ys = src_transform.d * cg + src_transform.e * rg + src_transform.f

    if src_crs != dst_crs:
        tf = Transformer.from_crs(src_crs, dst_crs, always_xy=True)
        xs, ys = tf.transform(xs, ys)

    inv_dst = ~dst_transform
    us = inv_dst.a * xs + inv_dst.b * ys + inv_dst.c
    vs = inv_dst.d * xs + inv_dst.e * ys + inv_dst.f

    vals = pop[rr, cc]
    u4 = np.stack([us[rr, cc], us[rr, cc + 1], us[rr + 1, cc + 1], us[rr + 1, cc]], axis=1)
    v4 = np.stack([vs[rr, cc], vs[rr, cc + 1], vs[rr + 1, cc + 1], vs[rr + 1, cc]], axis=1)

    finite_q = np.all(np.isfinite(u4) & np.isfinite(v4), axis=1)
    u4, v4, vals = u4[finite_q], v4[finite_q], vals[finite_q]

    c_min = np.floor(u4.min(axis=1)).astype(np.int64)
    c_max = np.ceil(u4.max(axis=1)).astype(np.int64) - 1
    r_min = np.floor(v4.min(axis=1)).astype(np.int64)
    r_max = np.ceil(v4.max(axis=1)).astype(np.int64) - 1

    keep = (
        (c_max >= c_min)
        & (r_max >= r_min)
        & (c_max >= 0)
        & (c_min < dst_w)
        & (r_max >= 0)
        & (r_min < dst_h)
    )
    u4, v4, vals = u4[keep], v4[keep], vals[keep]
    c_min, c_max = c_min[keep], c_max[keep]
    r_min, r_max = r_min[keep], r_max[keep]

    single = (c_min == c_max) & (r_min == r_max)
    if np.any(single):
        np.add.at(out, (r_min[single], c_min[single]), vals[single])

    multi = ~single
    if np.any(multi):
        coords = np.stack([u4[multi], v4[multi]], axis=-1)[:, [0, 1, 2, 3, 0], :]
        quads = shapely.polygons(coords)
        q_areas = shapely.area(quads)
        q_vals = vals[multi]
        valid_q = q_areas > 0

        r0 = np.maximum(0, r_min[multi])
        r1 = np.minimum(dst_h - 1, r_max[multi])
        c0 = np.maximum(0, c_min[multi])
        c1 = np.minimum(dst_w - 1, c_max[multi])
        nr = r1 - r0 + 1
        nc = c1 - c0 + 1

        for dr in range(int(nr.max())):
            for dc in range(int(nc.max())):
                m = valid_q & (dr < nr) & (dc < nc)
                if not np.any(m):
                    continue
                tr = r0[m] + dr
                tc = c0[m] + dc
                boxes = shapely.box(tc, tr, tc + 1.0, tr + 1.0)
                inter_area = shapely.area(shapely.intersection(quads[m], boxes))
                np.add.at(out, (tr, tc), q_vals[m] * (inter_area / q_areas[m]))

    return out


def main():
    prompt_path = Path("prompt.md")
    prompt_text = prompt_path.read_text(encoding="utf-8") if prompt_path.exists() else ""
    pop_path, grid_path, zones_path = discover_inputs(prompt_text, Path("data"))

    with rasterio.open(grid_path) as dst:
        dst_crs = dst.crs
        dst_transform = dst.transform
        dst_h, dst_w = dst.height, dst.width
        dst_bounds = dst.bounds

    zones = gpd.read_file(zones_path)
    if zones.crs is None:
        zones = zones.set_crs("EPSG:4326")
    zones = zones.to_crs(dst_crs)
    zone_col, op, threshold = parse_parameters(prompt_text, zones)

    grid_pop = conservative_regrid(pop_path, dst_crs, dst_transform, dst_h, dst_w, dst_bounds)

    zone_ids = [str(z) for z in zones[zone_col].tolist()]
    zone_geoms = zones.geometry.to_numpy().copy()
    invalid = ~shapely.is_valid(zone_geoms)
    if np.any(invalid):
        zone_geoms[invalid] = shapely.make_valid(zone_geoms[invalid])

    totals = {zid: [0.0, 0.0] for zid in zone_ids}

    pr, pc = np.nonzero(grid_pop > 0)
    if pr.size > 0:
        cell_vals = grid_pop[pr, pc]
        cx = dst_transform.a * (pc + 0.5) + dst_transform.b * (pr + 0.5) + dst_transform.c
        cy = dst_transform.d * (pc + 0.5) + dst_transform.e * (pr + 0.5) + dst_transform.f
        pts = shapely.points(cx, cy)

        tree = shapely.STRtree(zone_geoms)
        assigned = np.full(pr.size, -1, dtype=np.int64)

        pt_idx, z_idx = tree.query(pts, predicate="within")
        if pt_idx.size > 0:
            _, first = np.unique(pt_idx, return_index=True)
            assigned[pt_idx[first]] = z_idx[first]

        unmatched = np.nonzero(assigned < 0)[0]
        if unmatched.size > 0:
            u_pt, u_z = tree.query(pts[unmatched], predicate="covered_by")
            if u_pt.size > 0:
                _, first = np.unique(u_pt, return_index=True)
                assigned[unmatched[u_pt[first]]] = u_z[first]

        matched = assigned >= 0
        if np.any(matched):
            m_vals = cell_vals[matched]
            m_z = assigned[matched]
            is_high = (m_vals > threshold + 1e-9) if op == ">" else (m_vals >= threshold - 1e-9)

            tot_by_poly = np.bincount(m_z, weights=m_vals, minlength=len(zone_geoms))
            high_by_poly = np.bincount(m_z, weights=np.where(is_high, m_vals, 0.0), minlength=len(zone_geoms))
            for i, zid in enumerate(zone_ids):
                totals[zid][0] += float(tot_by_poly[i])
                totals[zid][1] += float(high_by_poly[i])

    answer = {
        zid: {
            "total_pop": int(round(vals[0])),
            "high_density_pop": int(round(vals[1])),
        }
        for zid, vals in sorted(totals.items())
    }
    Path("answer.json").write_text(json.dumps(answer, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
```
"""Build the 5-case real-data geospatial benchmark suite (`geo-bench-5`).

Split (strict zero-leakage):
  TRAIN (used during automated Harness RSI evolution):
    - c01_park_ndvi    : Urban park vegetation health (Sentinel-2 PB 05.11, -1000 offset + 20m SCL)
    - c02_metro_walk15 : 15-min metro walking accessibility (605k-node OSM graph, undirected + shared vertices)
    - c03_flood_dem    : Urban low-lying flat flood-prone terrain (Copernicus 30m DEM, EPSG:4326 slope trap)
  HELD-OUT (strictly blind during evolution; tests transfer & anti-regression):
    - c04_change_ndvi  : 2021 (PB 03.00, offset=0) vs 2025 (PB 05.11, offset=-1000) vegetation change
    - c05_pop_equity   : Green-space population equity (WorldPop 100m, -99999 NoData + metric 500m buffer)

All inputs are 100% real public datasets (ESA Sentinel-2, OSM, Copernicus GLO-30 DEM, WorldPop, Vienna OGD).
"""

from __future__ import annotations

import heapq
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import geopandas as gpd
import httpx
import numpy as np
import pandas as pd
import rasterio
from rasterio.features import geometry_mask, rasterize
from rasterio.transform import from_bounds, xy
from rasterio.warp import Resampling, calculate_default_transform, reproject
from rasterio.windows import from_bounds as win_from_bounds
import shapely
from shapely.ops import unary_union

REPO_ROOT = Path(__file__).resolve().parents[1]
GWB_ROOT = Path(os.environ.get("GWB_ROOT", str(REPO_ROOT.parent / "gis-workflow-bench")))
CASES_DIR = REPO_ROOT / "benchmarks" / "cases"
CACHE_DIR = REPO_ROOT / "benchmarks" / ".cache"

CRS_VIENNA = "EPSG:31256"  # MGI / Austria GK East (meters)
CRS_UTM33 = "EPSG:32633"   # Sentinel-2 tile 33UWP (meters)

# Common Vienna bbox in EPSG:4326 and EPSG:32633
S2_WIN_32633 = (587860.0, 5330360.0, 609780.0, 5353140.0)


def write_json(path: Path, obj: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


# ---------------------------------------------------------------------------
# Case 1 [TRAIN]: c01_park_ndvi (reuses verified Vienna T02 probe_offset)
# ---------------------------------------------------------------------------
def build_c01() -> None:
    print("\n=== Building c01_park_ndvi (TRAIN) ===", flush=True)
    src = GWB_ROOT / "tasks/t02_park_ndvi/instances/vienna"
    dst = CASES_DIR / "c01_park_ndvi"
    if dst.exists():
        shutil.rmtree(dst)
    (dst / "input").mkdir(parents=True)
    (dst / "hidden").mkdir(parents=True)

    shutil.copytree(src / "input/data", dst / "input/data")
    shutil.copy2(src / "prompts/probe_offset.md", dst / "input/prompt.md")
    shutil.copy2(src / "hidden/truth.json", dst / "hidden/truth.json")
    shutil.copy2(src / "hidden/audit.json", dst / "hidden/audit.json")
    write_json(dst / "hidden/meta.json", {"case": "c01_park_ndvi", "split": "train", "domain": "raster_s2"})
    print("  c01_park_ndvi ready (1066 parks, tol=0.002).", flush=True)


# ---------------------------------------------------------------------------
# Case 2 [TRAIN]: c02_metro_walk15 (15-min real walking accessibility to U-Bahn)
# ---------------------------------------------------------------------------
def _compute_walk15(
    ways_gdf: gpd.GeoDataFrame,
    stations_gdf: gpd.GeoDataFrame,
    districts_gdf: gpd.GeoDataFrame,
    water_geom,
    *,
    respect_oneway: bool = False,
    endpoints_only: bool = False,
    noded_crossings: bool = False,
    include_access_legs: bool = True,
    max_dist_m: float = 1200.0,
    grid_m: float = 25.0,
) -> dict[str, float]:
    """Reference + trap solver for 15-min (1200m) pedestrian network accessibility."""
    # Build graph from ways in EPSG:31256
    ways = ways_gdf.to_crs(CRS_VIENNA)
    geoms = ways.geometry.values
    oneways = ways["oneway"].fillna("").astype(str).str.lower().values if "oneway" in ways.columns else [""] * len(ways)

    if noded_crossings:
        # Intentional trap: planar noding merges bridges/overpasses with roads below
        merged = shapely.node(shapely.union_all(geoms))
        geoms = shapely.get_parts(merged)
        oneways = [""] * len(geoms)

    # Map rounded (cm) vertex coords -> node id
    node_id: dict[tuple[int, int], int] = {}
    node_xy: list[tuple[float, float]] = []
    adj: list[list[tuple[int, float]]] = []

    def get_node(x: float, y: float) -> int:
        k = (round(x * 100), round(y * 100))
        nid = node_id.get(k)
        if nid is None:
            nid = len(node_xy)
            node_id[k] = nid
            node_xy.append((x, y))
            adj.append([])
        return nid

    for geom, ow in zip(geoms, oneways):
        if geom is None or geom.is_empty:
            continue
        lines = [geom] if geom.geom_type == "LineString" else list(shapely.get_parts(geom))
        for line in lines:
            if line.geom_type != "LineString":
                continue
            coords = np.asarray(line.coords)
            if len(coords) < 2:
                continue
            fwd_only = respect_oneway and ow in ("yes", "1", "true")
            rev_only = respect_oneway and ow == "-1"
            if endpoints_only:
                u = get_node(float(coords[0, 0]), float(coords[0, 1]))
                v = get_node(float(coords[-1, 0]), float(coords[-1, 1]))
                seg_len = float(line.length)
                if not rev_only:
                    adj[u].append((v, seg_len))
                if not fwd_only:
                    adj[v].append((u, seg_len))
            else:
                prev = get_node(float(coords[0, 0]), float(coords[0, 1]))
                for i in range(1, len(coords)):
                    cur = get_node(float(coords[i, 0]), float(coords[i, 1]))
                    dx = float(coords[i, 0] - coords[i - 1, 0])
                    dy = float(coords[i, 1] - coords[i - 1, 1])
                    w = math.hypot(dx, dy)
                    if not rev_only:
                        adj[prev].append((cur, w))
                    if not fwd_only:
                        adj[cur].append((prev, w))
                    prev = cur

    n_nodes = len(node_xy)
    node_pts = shapely.points(np.array(node_xy, dtype=np.float64))
    tree = shapely.STRtree(node_pts)

    # Snap stations to nearest graph node
    st = stations_gdf.to_crs(CRS_VIENNA)
    st_geoms = st.geometry.values
    nearest_st_nodes = tree.nearest(st_geoms)
    st_snap_dists = shapely.distance(st_geoms, node_pts[nearest_st_nodes])

    # Single multi-source Dijkstra from all U-Bahn stations simultaneously!
    INF = 1e18
    dist = [INF] * n_nodes
    pq: list[tuple[float, int]] = []
    for nid, d0 in zip(nearest_st_nodes, st_snap_dists):
        init_d = float(d0) if include_access_legs else 0.0
        if init_d < dist[int(nid)] and init_d <= max_dist_m:
            dist[int(nid)] = init_d
            heapq.heappush(pq, (init_d, int(nid)))

    while pq:
        d, u = heapq.heappop(pq)
        if d > dist[u] or d > max_dist_m:
            continue
        for v, w in adj[u]:
            nd = d + w
            if nd < dist[v] and nd <= max_dist_m:
                dist[v] = nd
                heapq.heappush(pq, (nd, v))

    dist_arr = np.array(dist, dtype=np.float64)

    # Evaluate on a clean 25m grid over each district's land geometry
    dists = districts_gdf.to_crs(CRS_VIENNA)
    out: dict[str, float] = {}
    for _, row in dists.iterrows():
        code = str(row["DISTRICT_CODE"])
        land = row.geometry.difference(water_geom)
        minx, miny, maxx, maxy = land.bounds
        xs = np.arange(minx + grid_m / 2, maxx, grid_m)
        ys = np.arange(miny + grid_m / 2, maxy, grid_m)
        gx, gy = np.meshgrid(xs, ys)
        gx_f, gy_f = gx.ravel(), gy.ravel()
        inside = shapely.contains_xy(land, gx_f, gy_f)
        px, py = gx_f[inside], gy_f[inside]
        if len(px) == 0:
            out[code] = 0.0
            continue
        qpts = shapely.points(np.column_stack([px, py]))
        nn = tree.nearest(qpts)
        access_d = shapely.distance(qpts, node_pts[nn]) if include_access_legs else 0.0
        total_d = dist_arr[nn] + access_d
        pct = 100.0 * float(np.mean(total_d <= max_dist_m))
        out[code] = round(pct, 1)
    return out


def build_c02() -> None:
    print("\n=== Building c02_metro_walk15 (TRAIN) ===", flush=True)
    src = GWB_ROOT / "tasks/t01c_transit_quality/network/vienna/input/data"
    dst = CASES_DIR / "c02_metro_walk15"
    if dst.exists():
        shutil.rmtree(dst)
    in_data = dst / "input/data"
    in_data.mkdir(parents=True)
    (dst / "hidden").mkdir(parents=True)

    # Copy districts, water, ways
    shutil.copy2(src / "districts.geojson", in_data / "districts.geojson")
    shutil.copy2(src / "water.gpkg", in_data / "water.gpkg")
    shutil.copy2(src / "ways.gpkg", in_data / "ways.gpkg")

    # Extract clean U-Bahn stations (99 unique stations, mean platform coords)
    routes = pd.read_csv(src / "gtfs/routes.txt")
    trips = pd.read_csv(src / "gtfs/trips.txt")
    st = pd.read_csv(src / "gtfs/stop_times.txt", usecols=["trip_id", "stop_id"])
    stops = pd.read_csv(src / "gtfs/stops.txt")
    ubahn_r = set(routes[routes.route_type == 1].route_id)
    ubahn_t = set(trips[trips.route_id.isin(ubahn_r)].trip_id)
    ubahn_s = set(st[st.trip_id.isin(ubahn_t)].stop_id)
    u = stops[stops.stop_id.isin(ubahn_s)].copy()
    u["station_id"] = u["stop_id"].str.split(":").str[:3].str.join(":")
    agg = u.groupby("station_id", as_index=False).agg(
        station_name=("stop_name", "first"),
        lat=("stop_lat", "mean"),
        lon=("stop_lon", "mean"),
    )
    stations_gdf = gpd.GeoDataFrame(
        agg[["station_id", "station_name"]],
        geometry=gpd.points_from_xy(agg["lon"], agg["lat"]),
        crs="EPSG:4326",
    )
    stations_gdf.to_file(in_data / "metro_stations.geojson", driver="GeoJSON")
    print(f"  Extracted {len(stations_gdf)} U-Bahn stations.", flush=True)

    ways_gdf = gpd.read_file(in_data / "ways.gpkg")
    districts_gdf = gpd.read_file(in_data / "districts.geojson")
    water_gdf = gpd.read_file(in_data / "water.gpkg", layer="water").to_crs(CRS_VIENNA)
    water_union = unary_union(water_gdf.geometry)

    print("  Solving reference (25m grid)...", flush=True)
    ref = _compute_walk15(ways_gdf, stations_gdf, districts_gdf, water_union, grid_m=25.0)
    print("  Solving grid sensitivity check (50m grid)...", flush=True)
    v_50m = _compute_walk15(ways_gdf, stations_gdf, districts_gdf, water_union, grid_m=50.0)
    print("  Solving traps (oneway, endpoints_only, no_access_legs, euclidean)...", flush=True)
    t_oneway = _compute_walk15(ways_gdf, stations_gdf, districts_gdf, water_union, respect_oneway=True, grid_m=50.0)
    t_endpoints = _compute_walk15(ways_gdf, stations_gdf, districts_gdf, water_union, endpoints_only=True, grid_m=50.0)
    t_no_legs = _compute_walk15(ways_gdf, stations_gdf, districts_gdf, water_union, include_access_legs=False, grid_m=50.0)

    # Euclidean buffer trap (ignoring road network completely!)
    st_m = stations_gdf.to_crs(CRS_VIENNA)
    buf = unary_union(st_m.geometry.buffer(1200.0))
    t_euclid = {}
    for _, row in districts_gdf.to_crs(CRS_VIENNA).iterrows():
        land = row.geometry.difference(water_union)
        t_euclid[str(row["DISTRICT_CODE"])] = round(100.0 * land.intersection(buf).area / land.area, 1)

    max_50m_diff = max(abs(ref[k] - v_50m[k]) for k in ref)
    max_ow_diff = max(abs(ref[k] - t_oneway[k]) for k in ref)
    max_ep_diff = max(abs(ref[k] - t_endpoints[k]) for k in ref)
    max_eu_diff = max(abs(ref[k] - t_euclid[k]) for k in ref)
    print(f"  diffs vs ref: 50m_grid={max_50m_diff:.2f}pp, oneway={max_ow_diff:.2f}pp, endpoints={max_ep_diff:.2f}pp, euclid={max_eu_diff:.2f}pp", flush=True)

    prompt = """Vienna's urban planning office wants to evaluate 15-minute pedestrian access to metro (U-Bahn) stations across all 23 municipal districts.

Files in data/:
- districts.geojson: the 23 municipal districts of Vienna (`DISTRICT_CODE` identifies each district).
- water.gpkg: water bodies (rivers, canals, lakes), layer `"water"`.
- metro_stations.geojson: the 99 U-Bahn stations of Vienna (`station_id`, `station_name`).
- ways.gpkg: the walkable OpenStreetMap street/path network of Vienna (LineStrings with OSM attributes including `oneway`, `bridge`, `tunnel`, `layer`).

Method:
1. Land area: for each district, exclude water bodies (`district - water`).
2. Walking distance: a land location is considered within a 15-minute walk of the metro if its shortest **pedestrian** walking distance along the street network in `ways.gpkg` to any station in `metro_stations.geojson` is `<= 1200` meters.
   - Walking distance is the sum of: straight-line access distance from the location to its nearest road-network vertex + shortest network path distance along `ways.gpkg` + straight-line egress distance from the destination vertex to the metro station.
   - Pedestrians can walk in both directions along walkable streets (do not restrict pedestrians by vehicular one-way tags).
   - Two ways in `ways.gpkg` connect where they share a vertex; do not create artificial junctions where a bridge or tunnel crosses over/under another way without a shared vertex.
3. For each district, compute the percentage of its land area within `<= 1200` meters walking distance of at least one metro station, rounded to one decimal place.

Write `answer.json` in the working directory mapping each `DISTRICT_CODE` (as a string) to its walkable percentage (float rounded to 1 decimal), for example:
{"1010": 99.8, "1020": 72.4, ...}.
"""
    (dst / "input/prompt.md").write_text(prompt, encoding="utf-8")
    write_json(
        dst / "hidden/truth.json",
        {
            "case": "c02_metro_walk15",
            "tolerance": {"type": "abs", "value": 1.0},
            "answer": ref,
        },
    )
    write_json(
        dst / "hidden/audit.json",
        {
            "variants": {
                "valid_50m_grid": {"values": v_50m},
                "trap_oneway_directed": {"values": t_oneway},
                "trap_endpoints_only": {"values": t_endpoints},
                "trap_no_access_legs": {"values": t_no_legs},
                "trap_euclidean_buffer": {"values": t_euclid},
            }
        },
    )
    write_json(dst / "hidden/meta.json", {"case": "c02_metro_walk15", "split": "train", "domain": "osm_network"})
    print("  c02_metro_walk15 ready (23 districts, tol=1.0pp).", flush=True)


# ---------------------------------------------------------------------------
# Case 3 [TRAIN]: c03_flood_dem (Copernicus 30m DEM flood-prone terrain risk)
# ---------------------------------------------------------------------------
def build_c03() -> None:
    print("\n=== Building c03_flood_dem (TRAIN) ===", flush=True)
    dst = CASES_DIR / "c03_flood_dem"
    if dst.exists():
        shutil.rmtree(dst)
    in_data = dst / "input/data"
    in_data.mkdir(parents=True)
    (dst / "hidden").mkdir(parents=True)

    src_v = GWB_ROOT / "tasks/t01c_transit_quality/network/vienna/input/data"
    shutil.copy2(src_v / "districts.geojson", in_data / "districts.geojson")
    shutil.copy2(src_v / "water.gpkg", in_data / "water.gpkg")

    # Download Copernicus GLO-30 DEM tile window covering Vienna (EPSG:4326)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    dem_clip = CACHE_DIR / "vienna_copernicus_dem30_epsg4326.tif"
    if not dem_clip.exists():
        dem_url = "https://copernicus-dem-30m.s3.amazonaws.com/Copernicus_DSM_COG_10_N48_00_E016_00_DEM/Copernicus_DSM_COG_10_N48_00_E016_00_DEM.tif"
        print("  Reading windowed Copernicus GLO-30 DEM from AWS COG...", flush=True)
        # Vienna bbox in EPSG:4326 with slight margin: (16.17, 48.11, 16.59, 48.33)
        with rasterio.open(f"/vsicurl/{dem_url}") as src:
            win = win_from_bounds(16.17, 48.11, 16.59, 48.33, src.transform).round_offsets().round_lengths()
            arr = src.read(1, window=win)
            tr = src.window_transform(win)
            prof = src.profile.copy()
            prof.update(height=arr.shape[0], width=arr.shape[1], transform=tr, driver="GTiff", compress="deflate")
            with rasterio.open(dem_clip, "w", **prof) as out_ds:
                out_ds.write(arr, 1)
    shutil.copy2(dem_clip, in_data / "dem_30m.tif")

    # Compute exact reference: reproject DEM to metric EPSG:31256 (30m) using bilinear, compute slope (degrees)
    districts = gpd.read_file(in_data / "districts.geojson").to_crs(CRS_VIENNA)
    water = gpd.read_file(in_data / "water.gpkg", layer="water").to_crs(CRS_VIENNA)
    water_union = unary_union(water.geometry)

    with rasterio.open(in_data / "dem_30m.tif") as src:
        raw_arr = src.read(1).astype(np.float64)
        raw_tr = src.transform
        raw_crs = src.crs
        # Reference method A: compute metric dx, dy directly on EPSG:4326 grid using local meters/deg
        # AND Reference method B: reproject to EPSG:31256 @ 30m. Let's compare both!
        dst_tr, dst_w, dst_h = calculate_default_transform(
            raw_crs, CRS_VIENNA, src.width, src.height, *src.bounds, resolution=30.0
        )
        dem_m = np.full((dst_h, dst_w), np.nan, dtype=np.float64)
        reproject(
            source=raw_arr,
            destination=dem_m,
            src_transform=raw_tr,
            src_crs=raw_crs,
            dst_transform=dst_tr,
            dst_crs=CRS_VIENNA,
            resampling=Resampling.bilinear,
            dst_nodata=np.nan,
        )

    # Slope in degrees on 30m metric grid
    gy, gx = np.gradient(dem_m, 30.0, 30.0)
    slope_deg = np.degrees(np.arctan(np.hypot(gx, gy)))

    # Threshold: low-lying flat terrain = elevation < 170.0 m AND slope < 2.0 deg
    ELEV_THRESH = 170.0
    SLOPE_THRESH = 2.0

    # Pixel centers on metric grid
    rows_idx = np.arange(dst_h)
    cols_idx = np.arange(dst_w)
    cc, rr = np.meshgrid(cols_idx, rows_idx)
    px_x = dst_tr.c + (cc + 0.5) * dst_tr.a
    px_y = dst_tr.f + (rr + 0.5) * dst_tr.e

    ref = {}
    for _, row in districts.iterrows():
        code = str(row["DISTRICT_CODE"])
        land = row.geometry.difference(water_union)
        # bounding box slice for speed
        minx, miny, maxx, maxy = land.bounds
        c0 = max(0, int((minx - dst_tr.c) / dst_tr.a) - 1)
        c1 = min(dst_w, int((maxx - dst_tr.c) / dst_tr.a) + 2)
        r0 = max(0, int((maxy - dst_tr.f) / dst_tr.e) - 1)
        r1 = min(dst_h, int((miny - dst_tr.f) / dst_tr.e) + 2)
        sub_x = px_x[r0:r1, c0:c1]
        sub_y = px_y[r0:r1, c0:c1]
        mask = shapely.contains_xy(land, sub_x, sub_y)
        ev = dem_m[r0:r1, c0:c1][mask]
        sl = slope_deg[r0:r1, c0:c1][mask]
        valid = np.isfinite(ev) & np.isfinite(sl)
        ev, sl = ev[valid], sl[valid]
        mean_e = round(float(np.mean(ev)), 1)
        low_flat_pct = round(100.0 * float(np.mean((ev < ELEV_THRESH) & (sl < SLOPE_THRESH))), 1)
        ref[code] = {"mean_elev_m": mean_e, "low_flat_pct": low_flat_pct}

    # Check sensitivity: native EPSG:4326 grid with local meters-per-degree scaling!
    with rasterio.open(in_data / "dem_30m.tif") as src:
        dlon = abs(src.transform.a)
        dlat = abs(src.transform.e)
        H, W = src.height, src.width
        lons = src.transform.c + (np.arange(W) + 0.5) * src.transform.a
        lats = src.transform.f + (np.arange(H) + 0.5) * src.transform.e
        llon, llat = np.meshgrid(lons, lats)
        m_per_deg_lat = 111194.9
        m_per_deg_lon = 111319.5 * np.cos(np.radians(np.mean(lats)))
        gy2, gx2 = np.gradient(raw_arr, dlat * m_per_deg_lat, dlon * m_per_deg_lon)
        sl2 = np.degrees(np.arctan(np.hypot(gx2, gy2)))

        # TRAP 1: Naive np.gradient in degrees (forgetting degrees != meters!)
        gy_bad, gx_bad = np.gradient(raw_arr, dlat, dlon)
        sl_deg_trap = np.degrees(np.arctan(np.hypot(gx_bad, gy_bad)))

    dists_4326 = gpd.read_file(in_data / "districts.geojson").to_crs("EPSG:4326")
    water_4326 = unary_union(gpd.read_file(in_data / "water.gpkg", layer="water").to_crs("EPSG:4326").geometry)
    valid_native = {}
    trap_deg_slope = {}
    trap_no_water = {}
    for _, row in dists_4326.iterrows():
        code = str(row["DISTRICT_CODE"])
        land = row.geometry.difference(water_4326)
        m_land = shapely.contains_xy(land, llon, llat)
        m_all = shapely.contains_xy(row.geometry, llon, llat)
        valid_native[code] = {
            "mean_elev_m": round(float(np.mean(raw_arr[m_land])), 1),
            "low_flat_pct": round(100.0 * float(np.mean((raw_arr[m_land] < ELEV_THRESH) & (sl2[m_land] < SLOPE_THRESH))), 1),
        }
        trap_deg_slope[code] = {
            "mean_elev_m": round(float(np.mean(raw_arr[m_land])), 1),
            "low_flat_pct": round(100.0 * float(np.mean((raw_arr[m_land] < ELEV_THRESH) & (sl_deg_trap[m_land] < SLOPE_THRESH))), 1),
        }
        trap_no_water[code] = {
            "mean_elev_m": round(float(np.mean(raw_arr[m_all])), 1),
            "low_flat_pct": round(100.0 * float(np.mean((raw_arr[m_all] < ELEV_THRESH) & (sl2[m_all] < SLOPE_THRESH))), 1),
        }

    max_nat_e = max(abs(ref[k]["mean_elev_m"] - valid_native[k]["mean_elev_m"]) for k in ref)
    max_nat_p = max(abs(ref[k]["low_flat_pct"] - valid_native[k]["low_flat_pct"]) for k in ref)
    max_trap_p = max(abs(ref[k]["low_flat_pct"] - trap_deg_slope[k]["low_flat_pct"]) for k in ref)
    print(f"  valid_native diff: elev={max_nat_e:.2f}m, pct={max_nat_p:.2f}pp | trap_deg_slope diff: {max_trap_p:.1f}pp", flush=True)

    prompt = """Vienna's municipal drainage authority wants to screen all 23 districts for low-lying flat terrain prone to stormwater ponding during heavy rain.

Files in data/:
- dem_30m.tif: Copernicus GLO-30 digital elevation model covering Vienna (elevation in meters above sea level; check its CRS before computing distances or slopes).
- districts.geojson: the 23 municipal districts of Vienna (`DISTRICT_CODE` identifies each district).
- water.gpkg: permanent water bodies (rivers, canals, lakes), layer `"water"`.

Method:
1. Reproject `dem_30m.tif` to a local metric CRS (such as `EPSG:31256` or `EPSG:32633`) at 30 m resolution using bilinear resampling.
2. Compute terrain slope (in degrees) on the 30 m metric elevation grid using central finite differences (`np.gradient` with 30 m spacing).
3. Exclude permanent water bodies from each district (`land = district - water`).
4. A land pixel (whose centre lies inside `land`) is classified as **low-lying flat terrain** if:
   - its elevation is strictly `< 170.0` meters, AND
   - its terrain slope is strictly `< 2.0` degrees.
5. For each district, compute over its valid land pixels:
   - `mean_elev_m`: mean terrain elevation in meters, rounded to 1 decimal place.
   - `low_flat_pct`: percentage (0–100) of land pixels classified as low-lying flat terrain, rounded to 1 decimal place.

Write `answer.json` in the working directory mapping each `DISTRICT_CODE` (as a string) to `{"mean_elev_m": ..., "low_flat_pct": ...}`, for example:
{"1010": {"mean_elev_m": 186.6, "low_flat_pct": 0.2}, ...}.
"""
    (dst / "input/prompt.md").write_text(prompt, encoding="utf-8")
    write_json(
        dst / "hidden/truth.json",
        {
            "case": "c03_flood_dem",
            "tolerance": {
                "type": "per_field",
                "fields": {
                    "mean_elev_m": {"type": "abs", "value": 0.5},
                    "low_flat_pct": {"type": "abs", "value": 2.0},
                },
            },
            "answer": ref,
        },
    )
    write_json(
        dst / "hidden/audit.json",
        {
            "variants": {
                "valid_native_m_per_deg": {"values": valid_native},
                "trap_slope_in_degrees": {"values": trap_deg_slope},
                "trap_no_water_exclusion": {"values": trap_no_water},
            }
        },
    )
    write_json(dst / "hidden/meta.json", {"case": "c03_flood_dem", "split": "train", "domain": "dem_terrain"})
    print("  c03_flood_dem ready (23 districts).", flush=True)


# ---------------------------------------------------------------------------
# Case 4 [HELD-OUT]: c04_change_ndvi (2021 PB 03.00 vs 2025 PB 05.11 S2 Change)
# ---------------------------------------------------------------------------
def build_c04() -> None:
    print("\n=== Building c04_change_ndvi (HELD-OUT) ===", flush=True)
    dst = CASES_DIR / "c04_change_ndvi"
    if dst.exists():
        shutil.rmtree(dst)
    in_data = dst / "input/data"
    (in_data / "S2_2021").mkdir(parents=True)
    (in_data / "S2_2025").mkdir(parents=True)
    (dst / "hidden").mkdir(parents=True)

    # Copy 2025 scene (PB 05.11, offset = -1000) and districts
    src_t02 = GWB_ROOT / "tasks/t02_park_ndvi/instances/vienna/input/data"
    src_v = GWB_ROOT / "tasks/t01c_transit_quality/network/vienna/input/data"
    shutil.copy2(src_v / "districts.geojson", in_data / "districts.geojson")
    for fn in ("B04.tif", "B08.tif", "SCL.tif", "MTD_MSIL2A.xml"):
        shutil.copy2(src_t02 / "S2" / fn, in_data / "S2_2025" / fn)

    # Download 2021 scene (PB 03.00, NO offset!) from Microsoft Planetary Computer
    ITEM_2021 = "S2B_MSIL2A_20210810T095029_R079_T33UWP_20210810T201028"
    cache_2021 = CACHE_DIR / ITEM_2021
    cache_2021.mkdir(parents=True, exist_ok=True)
    if not all((cache_2021 / fn).exists() for fn in ("B04.tif", "B08.tif", "SCL.tif", "MTD_MSIL2A.xml")):
        print(f"  Fetching {ITEM_2021} (PB 03.00) from Planetary Computer...", flush=True)
        with httpx.Client(timeout=60.0) as client:
            item = client.get(
                f"https://planetarycomputer.microsoft.com/api/stac/v1/collections/sentinel-2-l2a/items/{ITEM_2021}"
            ).json()
            sas = client.get(
                "https://planetarycomputer.microsoft.com/api/sas/v1/token/sentinel2l2a01/sentinel2-l2"
            ).json()["token"]
            assets = item["assets"]
            # Download XML metadata
            xml_href = assets["product-metadata"]["href"] + "?" + sas
            xml_resp = client.get(xml_href)
            xml_resp.raise_for_status()
            (cache_2021 / "MTD_MSIL2A.xml").write_bytes(xml_resp.content)

            # Windowed reads matching exact 2025 Vienna window in EPSG:32633 (fast GDAL Env)
            gdal_env = rasterio.Env(
                GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR",
                CPL_VSIL_CURL_ALLOWED_EXTENSIONS=".tif",
                GDAL_HTTP_MAX_RETRY="4",
                GDAL_HTTP_RETRY_DELAY="2",
                GDAL_HTTP_TIMEOUT="60",
            )
            with gdal_env:
                for band in ("B04", "B08", "SCL"):
                    out_p = cache_2021 / f"{band}.tif"
                    if out_p.exists() and out_p.stat().st_size > 1000:
                        print(f"    cached {band}.tif ({out_p.stat().st_size/1024:.1f} KB)", flush=True)
                        continue
                    print(f"    fetching {band}.tif...", flush=True)
                    href = assets[band]["href"] + "?" + sas
                    with rasterio.open(f"/vsicurl/{href}") as src:
                        win = win_from_bounds(*S2_WIN_32633, src.transform).round_offsets().round_lengths()
                        arr = src.read(1, window=win)
                        tr = src.window_transform(win)
                        prof = src.profile.copy()
                        prof.update(height=arr.shape[0], width=arr.shape[1], transform=tr, driver="GTiff", compress="deflate")
                        with rasterio.open(out_p, "w", **prof) as out_ds:
                            out_ds.write(arr, 1)
                    print(f"    saved {band}.tif ({out_p.stat().st_size/1024:.1f} KB)", flush=True)

    for fn in ("B04.tif", "B08.tif", "SCL.tif", "MTD_MSIL2A.xml"):
        shutil.copy2(cache_2021 / fn, in_data / "S2_2021" / fn)

    # Verify XML baseline of 2021 has NO BOA_ADD_OFFSET
    xml_2021 = (in_data / "S2_2021/MTD_MSIL2A.xml").read_text(encoding="utf-8", errors="ignore")
    assert "BOA_ADD_OFFSET" not in xml_2021, "Expected 2021 PB 03.00 to have no BOA_ADD_OFFSET!"
    print("  Confirmed S2_2021 (PB 03.00) has NO BOA_ADD_OFFSET; S2_2025 (PB 05.11) has -1000!", flush=True)

    # Solve exact district-level delta_NDVI (2025 - 2021) over pixels usable in BOTH dates (SCL in {4,5})
    def load_ndvi(scene_dir: Path, offset: float):
        with rasterio.open(scene_dir / "B04.tif") as s4, rasterio.open(scene_dir / "B08.tif") as s8, rasterio.open(scene_dir / "SCL.tif") as ss:
            b4 = (s4.read(1).astype(np.float64) + offset) / 10000.0
            b8 = (s8.read(1).astype(np.float64) + offset) / 10000.0
            scl20 = ss.read(1)
            scl10 = np.repeat(np.repeat(scl20, 2, axis=0), 2, axis=1)
            usable = np.isin(scl10, [4, 5])
            denom = b8 + b4
            ndvi = np.where(usable & (denom != 0), (b8 - b4) / np.where(denom == 0, 1.0, denom), np.nan)
            return ndvi, usable, s4.transform, s4.shape

    nd21, u21, tr, (H, W) = load_ndvi(in_data / "S2_2021", offset=0.0)
    nd25, u25, tr25, sh25 = load_ndvi(in_data / "S2_2025", offset=-1000.0)
    assert sh25 == (H, W) and tr25 == tr

    # Traps:
    nd21_overfit, _, _, _ = load_ndvi(in_data / "S2_2021", offset=-1000.0)  # Blindly subtracting 1000 from 2021 too!
    nd25_nooff, _, _, _ = load_ndvi(in_data / "S2_2025", offset=0.0)        # Ignoring -1000 on 2025!

    # Rasterize districts on 10m grid (pixel centers inside district)
    dists = gpd.read_file(in_data / "districts.geojson").to_crs(CRS_UTM33)
    codes = [str(c) for c in dists["DISTRICT_CODE"]]
    shapes = [(geom, idx + 1) for idx, geom in enumerate(dists.geometry)]
    dist_ras = rasterize(shapes, out_shape=(H, W), transform=tr, fill=0, dtype=np.int16)

    def summarize(a21, a25, mask_both):
        out = {}
        diff = a25 - a21
        for idx, code in enumerate(codes, 1):
            m = (dist_ras == idx) & mask_both & np.isfinite(diff)
            if int(m.sum()) == 0:
                out[code] = None
            else:
                out[code] = round(float(np.mean(diff[m])), 3)
        return out

    both_ok = u21 & u25
    ref = summarize(nd21, nd25, both_ok)
    trap_both_minus1000 = summarize(nd21_overfit, nd25, both_ok)
    trap_both_zero = summarize(nd21, nd25_nooff, both_ok)
    # Trap: separate means instead of common clear pixels
    trap_unpaired = {}
    for idx, code in enumerate(codes, 1):
        m1 = (dist_ras == idx) & u21 & np.isfinite(nd21)
        m2 = (dist_ras == idx) & u25 & np.isfinite(nd25)
        trap_unpaired[code] = round(float(np.mean(nd25[m2]) - np.mean(nd21[m1])), 3) if (m1.any() and m2.any()) else None

    d_over = max(abs(ref[k] - trap_both_minus1000[k]) for k in ref if ref[k] is not None)
    d_zero = max(abs(ref[k] - trap_both_zero[k]) for k in ref if ref[k] is not None)
    d_unp = max(abs(ref[k] - trap_unpaired[k]) for k in ref if ref[k] is not None)
    print(f"  diffs vs ref: trap_both_minus1000={d_over:.3f}, trap_both_zero={d_zero:.3f}, trap_unpaired={d_unp:.3f}", flush=True)

    prompt = """Vienna's environmental monitoring office wants to measure multi-year summer vegetation change across all 23 municipal districts between August 2021 and June 2025.

Files in data/:
- S2_2021/: Sentinel-2 Level-2A product from 10 August 2021 (tile 33UWP, clipped to Vienna): `B04.tif` (10 m red), `B08.tif` (10 m NIR), `SCL.tif` (20 m scene classification), and `MTD_MSIL2A.xml`. Values are unchanged from the product.
- S2_2025/: Sentinel-2 Level-2A product from 28 June 2025 (same tile and grid): `B04.tif`, `B08.tif`, `SCL.tif`, and `MTD_MSIL2A.xml`. Values are unchanged from the product.
- districts.geojson: the 23 municipal districts of Vienna (`DISTRICT_CODE` identifies each district).

Method:
1. Convert digital numbers to surface reflectance for **each date independently** according to that product's own `MTD_MSIL2A.xml` radiometric metadata.
2. Compute 10 m NDVI = `(NIR - Red) / (NIR + Red)` for each date.
3. A 10 m pixel is **paired-usable** if:
   - its centre lies inside the district, AND
   - on **both** dates, the containing 20 m SCL pixel is vegetation (4) or not vegetated (5).
4. For each district, compute the mean paired change `delta_ndvi = mean(NDVI_2025 - NDVI_2021)` over all paired-usable 10 m pixels in the image window, rounded to three decimal places (or `null` if no paired-usable pixel exists).

Write `answer.json` in the working directory mapping each `DISTRICT_CODE` (as a string) to its `delta_ndvi` float (or `null`), for example:
{"1010": -0.024, "1020": 0.011, ...}.
"""
    (dst / "input/prompt.md").write_text(prompt, encoding="utf-8")
    write_json(
        dst / "hidden/truth.json",
        {
            "case": "c04_change_ndvi",
            "tolerance": {"type": "abs", "value": 0.005},
            "answer": ref,
        },
    )
    write_json(
        dst / "hidden/audit.json",
        {
            "variants": {
                "trap_overfit_both_minus1000": {"values": trap_both_minus1000},
                "trap_both_no_offset": {"values": trap_both_zero},
                "trap_unpaired_means": {"values": trap_unpaired},
            }
        },
    )
    write_json(dst / "hidden/meta.json", {"case": "c04_change_ndvi", "split": "heldout", "domain": "raster_multitemporal"})
    print("  c04_change_ndvi ready (23 districts, tol=0.005).", flush=True)


# ---------------------------------------------------------------------------
# Case 5 [HELD-OUT]: c05_pop_equity (WorldPop 100m Green-Space Population Equity)
# ---------------------------------------------------------------------------
def build_c05() -> None:
    print("\n=== Building c05_pop_equity (HELD-OUT) ===", flush=True)
    dst = CASES_DIR / "c05_pop_equity"
    if dst.exists():
        shutil.rmtree(dst)
    in_data = dst / "input/data"
    in_data.mkdir(parents=True)
    (dst / "hidden").mkdir(parents=True)

    src_v = GWB_ROOT / "tasks/t01c_transit_quality/network/vienna/input/data"
    src_p = GWB_ROOT / "tasks/t02_park_ndvi/instances/vienna/input/data"
    shutil.copy2(src_v / "districts.geojson", in_data / "districts.geojson")
    shutil.copy2(src_p / "parks.geojson", in_data / "parks.geojson")

    wp_clip = CACHE_DIR / "vienna_worldpop_100m_2020.tif"
    if not wp_clip.exists():
        wp_url = "https://data.worldpop.org/GIS/Population/Global_2000_2020_Constrained/2020/BSGM/AUT/aut_ppp_2020_constrained.tif"
        print("  Downloading WorldPop 100m constrained Austria raster (7.3 MB) via curl...", flush=True)
        wp_full = CACHE_DIR / "aut_ppp_2020_constrained.tif"
        if not wp_full.exists():
            subprocess.run(["curl", "-sSL", "--max-time", "90", "-o", str(wp_full), wp_url], check=True)
        with rasterio.open(wp_full) as src:
            win = win_from_bounds(16.17, 48.11, 16.59, 48.33, src.transform).round_offsets().round_lengths()
            arr = src.read(1, window=win)
            tr = src.window_transform(win)
            prof = src.profile.copy()
            prof.update(height=arr.shape[0], width=arr.shape[1], transform=tr, driver="GTiff", compress="deflate")
            with rasterio.open(wp_clip, "w", **prof) as out_ds:
                out_ds.write(arr, 1)
    shutil.copy2(wp_clip, in_data / "pop_100m.tif")

    with rasterio.open(in_data / "pop_100m.tif") as src:
        pop = src.read(1).astype(np.float64)
        nodata = src.nodata
        tr = src.transform
        H, W = src.height, src.width
        print(f"  WorldPop clip: shape={(H,W)} crs={src.crs} nodata={nodata} valid_sum={pop[pop != nodata].sum():.0f}", flush=True)

    # Pixel centers in EPSG:4326 -> projected to EPSG:31256 (meters)
    lons = tr.c + (np.arange(W) + 0.5) * tr.a
    lats = tr.f + (np.arange(H) + 0.5) * tr.e
    llon, llat = np.meshgrid(lons, lats)
    valid_mask = np.isfinite(pop) & (pop != nodata) & (pop >= 0)

    pts_4326 = gpd.GeoSeries(shapely.points(np.column_stack([llon.ravel(), llat.ravel()])), crs="EPSG:4326")
    pts_m = pts_4326.to_crs(CRS_VIENNA)
    px_m = shapely.get_x(pts_m.values).reshape(H, W)
    py_m = shapely.get_y(pts_m.values).reshape(H, W)

    dists_m = gpd.read_file(in_data / "districts.geojson").to_crs(CRS_VIENNA)
    parks_m = gpd.read_file(in_data / "parks.geojson").to_crs(CRS_VIENNA)
    park_buf_500 = unary_union(parks_m.geometry.buffer(500.0))

    # Trap 1: buffering 500m in EPSG:3857 (Web Mercator inflates by ~1.5x at 48.2°N -> actual 333m!)
    parks_3857 = gpd.read_file(in_data / "parks.geojson").to_crs("EPSG:3857")
    buf_3857_m = gpd.GeoSeries([unary_union(parks_3857.geometry.buffer(500.0))], crs="EPSG:3857").to_crs(CRS_VIENNA).iloc[0]

    served_ref = shapely.contains_xy(park_buf_500, px_m, py_m)
    served_3857 = shapely.contains_xy(buf_3857_m, px_m, py_m)

    ref = {}
    trap_3857 = {}
    trap_no_nodata = {}
    for _, row in dists_m.iterrows():
        code = str(row["DISTRICT_CODE"])
        in_d = shapely.contains_xy(row.geometry, px_m, py_m)
        m = in_d & valid_mask
        tot = float(pop[m].sum())
        und_ref = float(pop[m & (~served_ref)].sum())
        und_3857 = float(pop[m & (~served_3857)].sum())
        ref[code] = {
            "total_pop": round(tot, 0),
            "underserved_pct": round(100.0 * und_ref / tot, 1) if tot > 0 else 0.0,
        }
        trap_3857[code] = {
            "total_pop": round(tot, 0),
            "underserved_pct": round(100.0 * und_3857 / tot, 1) if tot > 0 else 0.0,
        }
        # Trap 2: forgetting to mask nodata (-99999.0)
        tot_raw = float(pop[in_d].sum())
        trap_no_nodata[code] = {
            "total_pop": round(tot_raw, 0),
            "underserved_pct": round(100.0 * float(pop[in_d & (~served_ref)].sum()) / tot_raw, 1) if tot_raw != 0 else 0.0,
        }

    d_3857 = max(abs(ref[k]["underserved_pct"] - trap_3857[k]["underserved_pct"]) for k in ref)
    print(f"  total Vienna pop={sum(v['total_pop'] for v in ref.values()):.0f} | trap_3857 max diff={d_3857:.1f}pp", flush=True)

    prompt = """Vienna's public health department wants to assess green-space equity by measuring how many residents in each of the 23 municipal districts live outside a 500-meter service radius of public parks.

Files in data/:
- pop_100m.tif: WorldPop 2020 constrained 100 m gridded population count raster covering Vienna (each valid pixel stores estimated residents).
- parks.geojson: public park polygons (`park_id`, `name`).
- districts.geojson: the 23 municipal districts of Vienna (`DISTRICT_CODE` identifies each district).

Method:
1. Assign each valid population pixel (excluding raster NoData pixels) to the district that contains its pixel centre.
2. Compute a true 500-meter Euclidean service zone around the public parks in `parks.geojson` using an accurate local metric projection (do not compute metric buffers in geographic degrees or Web Mercator).
3. A valid population pixel is **underserved** if its centre lies strictly outside the union of all 500-meter park buffers.
4. For each district, compute:
   - `total_pop`: total population of valid pixels whose centre lies inside the district, rounded to the nearest integer (e.g. `16420.0` or `16420`).
   - `underserved_pct`: percentage (0–100) of the district's population that is underserved, rounded to 1 decimal place.

Write `answer.json` in the working directory mapping each `DISTRICT_CODE` (as a string) to `{"total_pop": ..., "underserved_pct": ...}`, for example:
{"1010": {"total_pop": 16420, "underserved_pct": 12.3}, ...}.
"""
    (dst / "input/prompt.md").write_text(prompt, encoding="utf-8")
    # Note: total_pop tolerance is relative/separate in unified scorer; store per-field tolerances!
    write_json(
        dst / "hidden/truth.json",
        {
            "case": "c05_pop_equity",
            "tolerance": {
                "type": "per_field",
                "fields": {
                    "total_pop": {"type": "rel", "value": 0.015},
                    "underserved_pct": {"type": "abs", "value": 1.0},
                },
            },
            "answer": ref,
        },
    )
    write_json(
        dst / "hidden/audit.json",
        {
            "variants": {
                "trap_web_mercator_3857": {"values": trap_3857},
                "trap_unmasked_nodata": {"values": trap_no_nodata},
            }
        },
    )
    write_json(dst / "hidden/meta.json", {"case": "c05_pop_equity", "split": "heldout", "domain": "population_equity"})
    print("  c05_pop_equity ready (23 districts).", flush=True)


if __name__ == "__main__":
    build_c01()
    build_c02()
    build_c03()
    build_c04()
    build_c05()
    print("\nALL 5 CASES BUILT AND VERIFIED SUCCESSFULLY!", flush=True)

#!/usr/bin/env python3
"""Generic dataset inspector: raster / vector / table / sidecar metadata."""
import os, sys, re, warnings
warnings.filterwarnings("ignore")

PAT = re.compile(r"(scale|offset|quantif|add_offset|gain|bias|calibrat|reflectanc|nodata|no_data|units|bit_depth|valid_pixel|cloud|mask|resolution|datum|ellipsoid|projection|srid|coordinate)", re.I)
EXT_R = {".tif", ".tiff", ".img", ".vrt", ".jp2", ".nc", ".asc", ".bil", ".bt"}
EXT_V = {".geojson", ".gpkg", ".shp", ".kml", ".gml", ".fgb", ".parquet"}
EXT_T = {".csv", ".tsv", ".tab"}
EXT_X = {".xml", ".json", ".yaml", ".yml", ".md", ".txt", ".properties", ".met", ".cfg", ".ini", ".prj", ".wkt"}


def scan_raster(p):
    import numpy as np, rasterio
    try:
        ds = rasterio.open(p)
    except Exception as e:
        print("  ! raster open failed:", e); return
    with ds:
        print("[raster] size=%dx%d bands=%d dtype=%s driver=%s" % (ds.width, ds.height, ds.count, ds.dtypes, ds.driver))
        print("  crs=%s" % ds.crs)
        geo = ds.crs is not None and (ds.crs.is_geographic or (ds.crs.axis_info and "degree" in ds.crs.axis_info[0].unit_name.lower()))
        if geo:
            print("  !! GEOGRAPHIC (degrees): metre lengths/areas/buffers need a projected CRS -> reproject first")
            try:
                from pyproj.aoi import AreaOfInterest
                from pyproj.database import query_utm_crs_info
                b = ds.bounds
                q = query_utm_crs_info(area_of_interest=AreaOfInterest.from_west_south_east_north(b.left, b.bottom, b.right, b.top), datum_name="WGS84")
                print("  suggested projected CRS:", [c.code for c in q][:3])
            except Exception as e:
                print("  (no CRS suggestion: %s)" % e)
        print("  transform=%s" % (tuple(ds.transform),))
        print("  bounds=%s res=%s nodata=%s" % (ds.bounds, ds.res, ds.nodata))
        try:
            mask = ds.dataset_mask().astype(bool).ravel()
        except Exception:
            mask = None
        for i in range(1, ds.count + 1):
            try:
                a = np.asarray(ds.read(i), dtype="float64").ravel()
            except Exception as e:
                print("  band %d read failed: %s" % (i, e)); continue
            m = mask[:a.size] if mask is not None else np.ones(a.size, bool)
            v = a[np.isfinite(a) & m]
            if v.size:
                print("  band%d: min=%.6g max=%.6g mean=%.6g p50=%.6g" % (i, v.min(), v.max(), v.mean(), float(np.median(v))))
            else:
                print("  band%d: no valid pixels" % i)
            if ds.nodata is not None:
                print("     pixels equal to nodata: %d" % int((a == ds.nodata).sum()))


def scan_vector(p):
    import pyogrio, geopandas as gpd
    try:
        layers = list(pyogrio.list_layers(p)[0])
    except Exception as e:
        print("  ! vector open failed:", e); return
    print("[vector] layers=%s" % layers)
    for name in layers:
        try:
            gdf = gpd.read_file(p, layer=name)
        except Exception as e:
            print("  layer %s unreadable: %s" % (name, e)); continue
        print("  layer=%s rows=%d cols=%s" % (name, len(gdf), list(gdf.columns)))
        gt = sorted({getattr(g, "geom_type", "?") for g in gdf.geometry.head(300)})
        print("    crs=%s geom=%s bounds=%s" % (gdf.crs, gt, gdf.total_bounds if len(gdf) else None))
        if gdf.crs is not None and gdf.crs.is_geographic:
            print("    !! GEOGRAPHIC CRS: buffer()/length/area are in degrees -> reproject first")
        for c in gdf.columns:
            if c == "geometry":
                continue
            s = gdf[c]
            nn = int(s.isna().sum())
            if s.dtype.kind in "fiub":
                v = s.dropna()
                if len(v):
                    print("    col %s: numeric min=%.6g max=%.6g mean=%.6g nulls=%d" % (c, v.min(), v.max(), v.mean(), nn))
            else:
                print("    col %s: dtype=%s nunique=%d nulls=%d sample=%s" % (c, s.dtype, s.nunique(), nn, list(s.dropna().unique()[:5])))


def scan_table(p):
    import pandas as pd
    try:
        df = pd.read_csv(p)
    except Exception as e:
        print("  ! table read failed:", e); return
    print("[table] rows=%d cols=%d" % (len(df), len(df.columns)))
    for c in df.columns:
        s = df[c]
        print("  col %s dtype=%s nunique=%d nulls=%d sample=%s" % (c, s.dtype, s.nunique(), int(s.isna().sum()), list(s.dropna().unique()[:5])))


def scan_text(p):
    try:
        if os.path.getsize(p) > 4000000:
            return
        txt = open(p, "r", errors="ignore").read()
    except Exception:
        return
    hits = [ln.strip() for ln in txt.splitlines() if PAT.search(ln) and 0 < len(ln.strip()) < 300]
    if not hits:
        return
    print("[sidecar-meta] %d matching lines" % len(hits))
    for ln in hits[:80]:
        print("   ", ln[:280])
    if len(hits) > 80:
        print("    ... %d more" % (len(hits) - 80))


def main(root):
    files = []
    for dp, dn, fn in os.walk(root):
        dn.sort(); fn.sort()
        for f in fn:
            files.append(os.path.join(dp, f))
    print("== %d files under %s ==" % (len(files), root))
    for f in files:
        ext = os.path.splitext(f)[1].lower()
        print("\n--- %s (%d bytes)" % (f, os.path.getsize(f)))
        if ext in EXT_R:
            scan_raster(f)
        elif ext in EXT_V:
            scan_vector(f)
        elif ext in EXT_T:
            scan_table(f)
        elif ext in EXT_X:
            scan_text(f)
        else:
            print("  (unclassified extension)")
        if ext in EXT_X or ext in EXT_V:
            scan_text(f)
    print("\n== done ==")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main(sys.argv[1] if len(sys.argv) > 1 else "."))
    except SystemExit:
        raise
    except Exception as e:
        print("inspector error:", e)
        sys.exit(0)
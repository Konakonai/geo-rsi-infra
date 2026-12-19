```python
import json
import re
from pathlib import Path

import geopandas as gpd
import numpy as np
import rasterio
from rasterio.enums import Resampling
from rasterio.features import rasterize
from rasterio.warp import reproject
from shapely.ops import unary_union
from shapely.validation import make_valid


def resolve_path(candidate: str, data_dir: Path) -> Path | None:
    cleaned = candidate.strip().strip("`'\"").rstrip(".,;:")
    for p in (Path(cleaned), data_dir / cleaned, data_dir / Path(cleaned).name):
        if p.is_file():
            return p
    return None


def discover_inputs(prompt_text: str, data_dir: Path) -> tuple[Path, Path, Path]:
    pop_path = grid_path = zones_path = None

    pattern = re.compile(
        r"(?:map\w*|consolidat\w+|project\w*|aggregat\w*|resampl\w*)[^\n]*?"
        r"`?([^\s`()]+\.tiff?)`?[^\n]*?(?:onto|to|into)[^\n]*?`?([^\s`()]+\.tiff?)`?",
        re.IGNORECASE,
    )
    for m in pattern.finditer(prompt_text):
        p1 = resolve_path(m.group(1), data_dir)
        p2 = resolve_path(m.group(2), data_dir)
        if p1 and p2 and p1.resolve() != p2.resolve():
            pop_path, grid_path = p1, p2
            break

    if pop_path is None or grid_path is None:
        tifs = sorted(
            p for p in data_dir.rglob("*") if p.is_file() and p.suffix.lower() in {".tif", ".tiff"}
        )
        grids = [p for p in tifs if any(k in p.name.lower() for k in ("target", "grid", "template"))]
        pops = [p for p in tifs if any(k in p.name.lower() for k in ("pop", "ppp", "resident")) and p not in grids]
        if grids and pops:
            grid_path = grid_path or grids[0]
            pop_path = pop_path or pops[0]
        elif len(tifs) == 2:
            def approx_meter_res(path: Path) -> float:
                with rasterio.open(path) as ds:
                    res = abs(ds.transform.a)
                    return res * 111_320.0 if (ds.crs and ds.crs.is_geographic) else res

            tifs_sorted = sorted(tifs, key=approx_meter_res)
            pop_path, grid_path = tifs_sorted[0], tifs_sorted[1]

    for m in re.finditer(r"`?([^\s`()]+\.(?:geojson|gpkg|shp))`?", prompt_text, re.IGNORECASE):
        zp = resolve_path(m.group(1), data_dir)
        if zp:
            zones_path = zp
            break

    if zones_path is None:
        vecs = sorted(
            p for p in data_dir.rglob("*")
            if p.is_file() and p.suffix.lower() in {".geojson", ".gpkg", ".shp"}
        )
        preferred = [
            p for p in vecs if any(k in p.name.lower() for k in ("zone", "district", "ward", "admin", "bound"))
        ]
        zones_path = (preferred or vecs)[0]

    return pop_path, grid_path, zones_path


def parse_threshold(prompt_text: str) -> tuple[str, float]:
    idx = prompt_text.lower().find("high_density")
    scopes = [prompt_text[idx:], prompt_text] if idx != -1 else [prompt_text]

    for scope in scopes:
        m = re.search(r"(>=|<=|>|<|≥|≤)\s*`?([0-9][0-9,]*(?:\.[0-9]+)?)`?", scope)
        if m:
            op = {
                "≥": ">=",
                "≤": "<=",
            }.get(m.group(1), m.group(1))
            return op, float(m.group(2).replace(",", ""))

        m = re.search(
            r"(?:at\s+least|minimum\s+of)\s+`?([0-9][0-9,]*(?:\.[0-9]+)?)`?\s*(?:residents|persons|people)",
            scope,
            re.IGNORECASE,
        )
        if m:
            return ">=", float(m.group(1).replace(",", ""))

        m = re.search(
            r"`?([0-9][0-9,]*(?:\.[0-9]+)?)`?\s+or\s+more\s+(?:residents|persons|people)",
            scope,
            re.IGNORECASE,
        )
        if m:
            return ">=", float(m.group(1).replace(",", ""))

        m = re.search(
            r"(?:more\s+than|exceeding|over|greater\s+than)\s+`?([0-9][0-9,]*(?:\.[0-9]+)?)`?\s*(?:residents|persons|people)",
            scope,
            re.IGNORECASE,
        )
        if m:
            return ">", float(m.group(1).replace(",", ""))

    raise ValueError("Could not parse high-density population threshold from prompt.md")


def find_zone_column(zones: gpd.GeoDataFrame, prompt_text: str) -> str:
    cols = [c for c in zones.columns if c != zones.geometry.name]
    tokens = re.findall(r"`([A-Za-z0-9_]+)`", prompt_text)
    for tok in tokens:
        if tok in cols:
            return tok
    lower_map = {c.lower(): c for c in cols}
    for tok in tokens:
        if tok.lower() in lower_map:
            return lower_map[tok.lower()]
    for c in cols:
        if "zone" in c.lower() or c.lower().endswith("id"):
            return c
    return cols[0]


def clean_polygonal(geom):
    if geom is None or geom.is_empty:
        return None
    if not geom.is_valid:
        geom = make_valid(geom)
    if geom.geom_type in ("Polygon", "MultiPolygon"):
        return None if geom.is_empty else geom
    polys = [
        g for g in getattr(geom, "geoms", [])
        if g.geom_type in ("Polygon", "MultiPolygon") and not g.is_empty
    ]
    return unary_union(polys) if polys else None


def main() -> None:
    data_dir = Path("data")
    prompt_path = Path("prompt.md")
    prompt_text = prompt_path.read_text(encoding="utf-8") if prompt_path.is_file() else ""

    pop_path, grid_path, zones_path = discover_inputs(prompt_text, data_dir)
    op, threshold = parse_threshold(prompt_text)

    with rasterio.open(grid_path) as tmpl:
        dst_crs = tmpl.crs
        dst_transform = tmpl.transform
        dst_shape = (tmpl.height, tmpl.width)

    dst_pop = np.zeros(dst_shape, dtype=np.float64)
    with rasterio.open(pop_path) as src:
        if src.width * src.height <= 50_000_000 or src.nodata is None:
            masked = src.read(1, masked=True)
            arr = np.ma.filled(masked, 0.0).astype(np.float64)
            arr[~np.isfinite(arr) | (arr < 0.0)] = 0.0
            reproject(
                source=arr,
                destination=dst_pop,
                src_transform=src.transform,
                src_crs=src.crs,
                src_nodata=None,
                dst_transform=dst_transform,
                dst_crs=dst_crs,
                dst_nodata=0.0,
                resampling=Resampling.sum,
            )
        else:
            reproject(
                source=rasterio.band(src, 1),
                destination=dst_pop,
                src_transform=src.transform,
                src_crs=src.crs,
                src_nodata=src.nodata,
                dst_transform=dst_transform,
                dst_crs=dst_crs,
                dst_nodata=0.0,
                resampling=Resampling.sum,
            )

    dst_pop = np.where(np.isfinite(dst_pop) & (dst_pop > 0.0), dst_pop, 0.0)

    zones = gpd.read_file(zones_path)
    if zones.crs is None:
        zones = zones.set_crs("EPSG:4326")
    if zones.crs != dst_crs:
        zones = zones.to_crs(dst_crs)

    zone_col = find_zone_column(zones, prompt_text)
    zone_ids_ordered: list[str] = []
    zid_to_code: dict[str, int] = {}
    shapes = []

    for geom, raw_zid in zip(zones.geometry, zones[zone_col]):
        zid = str(raw_zid)
        if zid not in zid_to_code:
            zid_to_code[zid] = len(zone_ids_ordered)
            zone_ids_ordered.append(zid)
        clean_geom = clean_polygonal(geom)
        if clean_geom is not None:
            shapes.append((clean_geom, zid_to_code[zid]))

    if shapes:
        zone_grid = rasterize(
            shapes,
            out_shape=dst_shape,
            transform=dst_transform,
            fill=-1,
            dtype=np.int32,
            all_touched=False,
        )
    else:
        zone_grid = np.full(dst_shape, -1, dtype=np.int32)

    valid_mask = zone_grid >= 0
    valid_codes = zone_grid[valid_mask]
    valid_pops = dst_pop[valid_mask]

    n_zones = len(zone_ids_ordered)
    totals = np.bincount(valid_codes, weights=valid_pops, minlength=n_zones)

    if op == ">=":
        hd_mask = valid_pops >= threshold
    elif op == ">":
        hd_mask = valid_pops > threshold
    elif op == "<=":
        hd_mask = valid_pops <= threshold
    else:
        hd_mask = valid_pops < threshold

    hd_totals = np.bincount(valid_codes[hd_mask], weights=valid_pops[hd_mask], minlength=n_zones)

    answer = {
        zid: {
            "total_pop": int(round(float(totals[code]))),
            "high_density_pop": int(round(float(hd_totals[code]))),
        }
        for code, zid in enumerate(zone_ids_ordered)
    }

    Path("answer.json").write_text(json.dumps(answer, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
```
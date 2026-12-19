```python
import json
import re
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import shapely
import xarray as xr


def discover_inputs(prompt_text: str) -> tuple[Path, Path]:
    data_dir = Path("data")

    nc_path = None
    for m in re.findall(r"(?:data/)?[^\s`'\"),:]+\.(?:nc4?|netcdf)\b", prompt_text, re.I):
        for p in (Path(m), data_dir / Path(m).name):
            if p.is_file():
                nc_path = p
                break
        if nc_path:
            break
    if nc_path is None:
        nc_path = sorted(data_dir.rglob("*.nc*"))[0]

    zones_path = None
    for m in re.findall(r"(?:data/)?[^\s`'\"),:]+\.(?:geojson|gpkg|shp|json)\b", prompt_text, re.I):
        if Path(m).name.lower() == "answer.json":
            continue
        for p in (Path(m), data_dir / Path(m).name):
            if p.is_file():
                zones_path = p
                break
        if zones_path:
            break
    if zones_path is None:
        for ext in ("*.geojson", "*.gpkg", "*.shp", "*.json"):
            found = [p for p in sorted(data_dir.rglob(ext)) if p.name.lower() != "answer.json"]
            if found:
                zones_path = found[0]
                break

    return nc_path, zones_path


def parse_time_window(prompt_text: str) -> tuple[pd.Timestamp | None, pd.Timestamp | None, bool]:
    def to_utc_naive(s: str) -> pd.Timestamp:
        ts = pd.Timestamp(s)
        return ts.tz_convert("UTC").tz_localize(None) if ts.tzinfo is not None else ts

    ts_matches = re.findall(
        r"\b\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}(?::\d{2})?(?:Z|[+-]\d{2}:?\d{2})?\b",
        prompt_text,
    )
    if ts_matches:
        parsed = [to_utc_naive(s) for s in ts_matches]
        return min(parsed), max(parsed), False

    date_matches = re.findall(r"\b\d{4}-\d{2}-\d{2}\b", prompt_text)
    if date_matches:
        t_start = pd.Timestamp(min(date_matches))
        t_end = pd.Timestamp(max(date_matches)) + pd.Timedelta(days=1)
        return t_start, t_end, True

    return None, None, True


def unit_to_mm_factor(units: str, dt_sec: float) -> float:
    u = (units or "m").strip().lower()
    if u in ("m", "meter", "meters", "metre", "metres") or u.startswith("m "):
        return 1000.0
    if u in ("cm", "centimeter", "centimeters", "centimetre", "centimetres"):
        return 10.0
    if u in (
        "mm",
        "millimeter",
        "millimeters",
        "millimetre",
        "millimetres",
        "kg m-2",
        "kg m**-2",
        "kg/m2",
        "kg/m^2",
        "kg m^-2",
    ):
        return 1.0
    if u in ("m s-1", "m s**-1", "m/s"):
        return 1000.0 * dt_sec
    if u in ("kg m-2 s-1", "kg m**-2 s**-1", "mm s-1", "mm/s"):
        return dt_sec
    if u in ("mm h-1", "mm/h", "mm hr-1", "mm/hr"):
        return dt_sec / 3600.0
    return 1000.0


def find_spatial_dim(da: xr.DataArray, names: set[str], std_name: str, unit_sub: str) -> str:
    for d in da.dims:
        attrs = da.coords[d].attrs if d in da.coords else {}
        if (
            d.lower() in names
            or attrs.get("standard_name", "").lower() == std_name
            or unit_sub in attrs.get("units", "").lower()
        ):
            return d
    raise ValueError(f"Cannot identify {std_name} dimension in {da.dims}")


def deaccumulate_if_needed(
    vals: np.ndarray,
    times: pd.DatetimeIndex,
    dt_sec: float,
    scale_mm: float,
    already_deaccumulated: bool,
) -> tuple[np.ndarray, bool]:
    if already_deaccumulated or len(times) < 4 or np.all(np.isnan(vals)):
        return vals, already_deaccumulated

    tol = max(1e-3, 2.0 * scale_mm)
    if float(np.nanmax(vals)) <= 10.0 * tol:
        return vals, False

    consec = [
        i
        for i in range(1, len(times))
        if abs((times[i] - times[i - 1]).total_seconds() - dt_sec) < 1.0
    ]
    if len(consec) < 3:
        return vals, False

    drops, gains = {}, {}
    for i in consec:
        d = vals[i] - vals[i - 1]
        all_na = bool(np.all(np.isnan(d)))
        drops[i] = 0.0 if all_na else float(np.nanmax(-d))
        gains[i] = 0.0 if all_na else float(np.nanmax(d))

    if (
        max(drops.values()) <= tol
        and sum(g > 10.0 * tol for g in gains.values()) >= 2
        and float(np.nanmean(vals[-1])) > float(np.nanmean(vals[0])) + 10.0 * tol
    ):
        out = vals.copy()
        for i in consec:
            out[i] = vals[i] - vals[i - 1]
        return out, True

    h1 = int(round(dt_sec / 3600.0)) % 24
    candidates = [
        {h1},
        {0},
        {h1, (h1 + 12) % 24},
        {(6 + h1) % 24, (18 + h1) % 24},
        {0, 12},
        {6, 18},
    ]
    for cand in candidates:
        non_r = [i for i in consec if times[i].hour not in cand]
        at_r = [i for i in consec if times[i].hour in cand]
        if len(non_r) < 3 or not at_r:
            continue
        if max(drops[i] for i in non_r) > tol:
            continue
        present_hours = {times[i].hour for i in at_r}
        if not all(max(drops[i] for i in at_r if times[i].hour == h) > 10.0 * tol for h in present_hours):
            continue
        if float(np.nanmax(vals[non_r])) <= 10.0 * tol:
            continue

        at_r_all = [i for i in range(len(times)) if times[i].hour in cand]
        zero_reset = float(np.nanmax(np.abs(vals[at_r_all]))) <= tol
        out = vals.copy()
        consec_set = set(consec)
        for i in range(1, len(times)):
            if i in consec_set and times[i].hour not in cand:
                out[i] = vals[i] - vals[i - 1]
            elif zero_reset and times[i].hour in cand:
                out[i] = 0.0
            else:
                out[i] = vals[i]
        return out, True

    return vals, False


def main() -> None:
    prompt_text = Path("prompt.md").read_text(encoding="utf-8") if Path("prompt.md").exists() else ""
    nc_path, zones_path = discover_inputs(prompt_text)

    m_dec = re.search(r"rounded to (\d+)\s+decimal", prompt_text, re.I)
    decimals = int(m_dec.group(1)) if m_dec else 2
    t_start, t_end, is_calendar_days = parse_time_window(prompt_text)
    backticks = re.findall(r"`([^`]+)`", prompt_text)

    with xr.open_dataset(nc_path) as ds:
        var_matches = [tok for tok in backticks if tok in ds.data_vars]
        if var_matches:
            var_name = var_matches[0]
        elif "tp" in ds.data_vars:
            var_name = "tp"
        else:
            var_name = next(
                v for v in ds.data_vars
                if not v.endswith(("_bnds", "_bounds")) and ds[v].ndim >= 2
            )

        da = ds[var_name]
        sf = da.encoding.get("scale_factor", 0.0)
        scale_raw = abs(float(np.asarray(sf).ravel()[0])) if sf is not None else 0.0
        units_attr = da.attrs.get("units") or da.attrs.get("GRIB_units") or "m"

        if "expver" in da.dims:
            da = da.sortby("expver").bfill(dim="expver").ffill(dim="expver").isel(expver=0, drop=True)
        if "number" in da.dims:
            da = da.isel(number=0, drop=True) if da.sizes["number"] == 1 else da.mean(dim="number", skipna=True)

        already_deaccumulated = False
        if "step" in da.dims and "time" in da.dims:
            if da.sizes["step"] > 1:
                sdiff = da.diff(dim="step")
                if float(sdiff.min(skipna=True)) >= -1e-4 and float(da.max(skipna=True)) > 0:
                    s0 = pd.to_timedelta(da.coords["step"].values[0])
                    if s0 == pd.Timedelta(0):
                        da = sdiff
                    else:
                        da = xr.concat([da.isel(step=0), sdiff], dim="step").assign_coords(step=da.coords["step"])
                    already_deaccumulated = True
            if "valid_time" in ds.coords and set(ds.coords["valid_time"].dims) == {"time", "step"}:
                vt = ds.coords["valid_time"]
            else:
                vt = ds["time"] + ds["step"]
            da = da.stack(vt_flat=("time", "step"))
            vt_vals = vt.stack(vt_flat=("time", "step")).values
            da = da.reset_index("vt_flat", drop=True).assign_coords(vt_flat=vt_vals).rename(vt_flat="valid_time")
            da = da.isel(valid_time=~pd.isna(da.coords["valid_time"].values)).sortby("valid_time")
            _, uniq_idx = np.unique(da.coords["valid_time"].values, return_index=True)
            da = da.isel(valid_time=np.sort(uniq_idx))
        elif "step" in da.dims and da.sizes["step"] == 1:
            da = da.isel(step=0, drop=True)

        lat_dim = find_spatial_dim(da, {"latitude", "lat", "y"}, "latitude", "degrees_north")
        lon_dim = find_spatial_dim(da, {"longitude", "lon", "long", "x"}, "longitude", "degrees_east")
        rem_dims = [d for d in da.dims if d not in (lat_dim, lon_dim)]
        time_dim = next((d for d in rem_dims if d.lower() in {"valid_time", "time", "date", "datetime", "t"}), None)
        if time_dim is None and rem_dims:
            time_dim = next(
                (d for d in rem_dims if d in da.coords and np.issubdtype(da.coords[d].dtype, np.datetime64)),
                rem_dims[0],
            )
        for d in list(da.dims):
            if d not in (time_dim, lat_dim, lon_dim) and da.sizes[d] == 1:
                da = da.isel({d: 0}, drop=True)

        da = da.transpose(time_dim, lat_dim, lon_dim).sortby(time_dim)

        if lon_dim in da.coords and da.coords[lon_dim].ndim == 1 and da.sizes[lon_dim] > 1:
            l0, l1 = float(da.coords[lon_dim].values[0]), float(da.coords[lon_dim].values[-1])
            if abs(l1 - l0) >= 359.99 and np.isclose((l1 - l0) % 360.0, 0.0, atol=1e-3):
                da = da.isel({lon_dim: slice(0, -1)})

        raw_t = da.coords[time_dim].values
        try:
            times = pd.DatetimeIndex(pd.to_datetime(raw_t))
        except Exception:
            times = pd.DatetimeIndex([pd.Timestamp(t.isoformat()) for t in raw_t])
        if times.tz is not None:
            times = times.tz_convert("UTC").tz_localize(None)

        bnds_mid = None
        bnds_name = ds[time_dim].attrs.get("bounds") if time_dim in ds.coords else None
        if not bnds_name:
            for cand in (f"{time_dim}_bnds", f"{time_dim}_bounds", "time_bnds", "time_bounds", "valid_time_bnds"):
                if cand in ds and ds[cand].shape == (len(times), 2):
                    bnds_name = cand
                    break
        if bnds_name and bnds_name in ds and ds[bnds_name].shape == (len(times), 2):
            bvals = ds[bnds_name].values
            try:
                b0 = pd.DatetimeIndex(pd.to_datetime(bvals[:, 0]))
                b1 = pd.DatetimeIndex(pd.to_datetime(bvals[:, 1]))
            except Exception:
                b0 = pd.DatetimeIndex([pd.Timestamp(t.isoformat()) for t in bvals[:, 0]])
                b1 = pd.DatetimeIndex([pd.Timestamp(t.isoformat()) for t in bvals[:, 1]])
            if b0.tz is not None:
                b0 = b0.tz_convert("UTC").tz_localize(None)
                b1 = b1.tz_convert("UTC").tz_localize(None)
            med_span = pd.Series(b1 - b0).median()
            if pd.Timedelta(0) < med_span <= pd.Timedelta(hours=6):
                bnds_mid = b0 + (b1 - b0) / 2

        lat_coord = next((da.coords[c] for c in ("latitude", "lat", lat_dim) if c in da.coords), da.coords[lat_dim])
        lon_coord = next((da.coords[c] for c in ("longitude", "lon", "long", lon_dim) if c in da.coords), da.coords[lon_dim])
        lat_vals = lat_coord.values.astype(np.float64)
        lon_vals = lon_coord.values.astype(np.float64)

        dt_sec = float(np.median(np.diff(times).astype("timedelta64[s]").astype(float))) if len(times) > 1 else 3600.0
        mm_factor = unit_to_mm_factor(units_attr, dt_sec)
        vals = da.values.astype(np.float64) * mm_factor

    p_1h, _ = deaccumulate_if_needed(vals, times, dt_sec, scale_raw * mm_factor, already_deaccumulated)

    if t_start is None or t_end is None:
        t_mask = np.ones(len(times), dtype=bool)
    elif bnds_mid is not None:
        t_mask = np.asarray((bnds_mid >= t_start) & (bnds_mid < t_end), dtype=bool)
    elif is_calendar_days:
        if t_end <= times[-1]:
            t_mask = np.asarray((times > t_start) & (times <= t_end), dtype=bool)
        else:
            t_mask = np.asarray((times >= t_start) & (times < t_end), dtype=bool)
    else:
        if t_start.hour == 0 and t_end.hour == 23:
            t_mask = np.asarray((times >= t_start) & (times <= t_end), dtype=bool)
        elif t_end <= times[-1] and np.any((times > t_start) & (times <= t_end)):
            t_mask = np.asarray((times > t_start) & (times <= t_end), dtype=bool)
        else:
            t_mask = np.asarray((times >= t_start) & (times <= t_end), dtype=bool)

    sub = p_1h[t_mask]
    all_nan = np.all(np.isnan(sub), axis=0)
    total_2d = np.maximum(np.nansum(sub, axis=0), 0.0)
    total_2d[all_nan] = np.nan

    gdf = gpd.read_file(zones_path)
    if gdf.crs is not None:
        gdf = gdf.to_crs("EPSG:4326")

    non_geom_cols = [c for c in gdf.columns if c != gdf.geometry.name]
    col_matches = [tok for tok in backticks if tok in non_geom_cols]
    if col_matches:
        zone_col = col_matches[0]
    elif "ZONE_ID" in non_geom_cols:
        zone_col = "ZONE_ID"
    else:
        zone_col = next(
            (c for c in non_geom_cols if c.lower() == "zone_id" or c.lower().endswith("id")),
            non_geom_cols[0],
        )

    gdf = gdf[gdf.geometry.notna() & ~gdf.geometry.is_empty].copy()
    if hasattr(shapely, "make_valid"):
        gdf["geometry"] = shapely.make_valid(gdf["geometry"])
    else:
        gdf["geometry"] = gdf["geometry"].buffer(0)
    gdf = gdf.dissolve(by=zone_col, sort=False)

    if lat_vals.ndim == 1 and lon_vals.ndim == 1:
        lon2d, lat2d = np.meshgrid(lon_vals, lat_vals)
    else:
        lon2d, lat2d = lon_vals, lat_vals

    minx, _, maxx, _ = gdf.total_bounds
    if maxx <= 180.0001:
        lon2d = ((lon2d + 180.0) % 360.0) - 180.0
    elif minx >= -0.0001 and maxx > 180.0001:
        lon2d = lon2d % 360.0

    valid_grid = ~np.isnan(total_2d)
    result = {}
    for zone_id, geom in gdf["geometry"].items():
        shapely.prepare(geom)
        mask = shapely.contains_xy(geom, lon2d, lat2d) & valid_grid
        if not np.any(mask):
            mask = shapely.intersects_xy(geom, lon2d, lat2d) & valid_grid
        if not np.any(mask) and np.any(valid_grid):
            rp = geom.representative_point()
            dist2 = np.where(valid_grid, (lon2d - rp.x) ** 2 + (lat2d - rp.y) ** 2, np.inf)
            val = float(total_2d.ravel()[int(np.argmin(dist2))])
        else:
            val = float(np.mean(total_2d[mask]))
        val = round(val, decimals)
        result[str(zone_id)] = 0.0 if val == 0.0 else val

    Path("answer.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
```
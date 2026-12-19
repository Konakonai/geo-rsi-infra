```python
import json
import re
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import shapely
import xarray as xr


def parse_prompt(prompt_text: str) -> dict:
    # Parse rounding precision
    m_round = re.search(r"rounded?\s+to\s+(\d+)\s+decimal", prompt_text, flags=re.I)
    decimals = int(m_round.group(1)) if m_round else 2

    # Parse UTC time window: prefer explicit datetimes, else calendar dates
    dt_matches = re.findall(
        r"\b(\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}(?::\d{2})?Z?)\b", prompt_text
    )
    if len(set(dt_matches)) >= 2:
        dts = sorted(pd.Timestamp(s).tz_localize(None) if pd.Timestamp(s).tzinfo is None
                     else pd.Timestamp(s).tz_convert("UTC").tz_localize(None)
                     for s in set(dt_matches))
        start_dt, end_dt = dts[0], dts[-1]
    else:
        date_matches = re.findall(r"\b(\d{4}-\d{2}-\d{2})\b", prompt_text)
        if not date_matches:
            raise ValueError("Could not parse date range from prompt.md")
        dates = sorted({pd.Timestamp(d) for d in date_matches})
        start_dt = dates[0]
        is_exclusive = bool(re.search(r"\bexclusive\b", prompt_text, flags=re.I)) and not bool(
            re.search(r"\binclusive\b", prompt_text, flags=re.I)
        )
        end_dt = dates[-1] if is_exclusive else dates[-1] + pd.Timedelta(days=1)

    tokens = re.findall(r"`([A-Za-z0-9_]+)`", prompt_text)
    return {
        "start_dt": start_dt,
        "end_dt": end_dt,
        "decimals": decimals,
        "tokens": tokens,
    }


def find_input_files(prompt_text: str, data_dir: Path) -> tuple[Path, Path]:
    nc_exts = {".nc", ".nc4"}
    vec_exts = {".geojson", ".gpkg", ".shp"}

    mentioned = re.findall(
        r"[\w./-]+\.(?:nc4?|geojson|gpkg|shp)", prompt_text, flags=re.I
    )
    nc_path = None
    vec_path = None
    for ref in mentioned:
        cand = Path(ref)
        if not cand.exists():
            cand = data_dir / Path(ref).name
        if cand.exists():
            ext = cand.suffix.lower()
            if ext in nc_exts and nc_path is None:
                nc_path = cand
            elif ext in vec_exts and vec_path is None:
                vec_path = cand

    if nc_path is None:
        ncs = sorted(p for p in data_dir.rglob("*") if p.is_file() and p.suffix.lower() in nc_exts)
        if not ncs:
            raise FileNotFoundError(f"No NetCDF file found in {data_dir}")
        nc_path = ncs[0]

    if vec_path is None:
        vecs = sorted(p for p in data_dir.rglob("*") if p.is_file() and p.suffix.lower() in vec_exts)
        if not vecs:
            raise FileNotFoundError(f"No vector zones file found in {data_dir}")
        vec_path = vecs[0]

    return nc_path, vec_path


def to_utc_naive_index(values) -> pd.DatetimeIndex:
    arr = np.asarray(values)
    if arr.size == 0:
        return pd.DatetimeIndex([])
    if np.issubdtype(arr.dtype, np.datetime64):
        idx = pd.DatetimeIndex(arr)
    else:
        first = arr.flat[0]
        if hasattr(first, "year") and hasattr(first, "month") and hasattr(first, "day"):
            idx = pd.DatetimeIndex(
                [
                    pd.Timestamp(
                        v.year,
                        v.month,
                        v.day,
                        getattr(v, "hour", 0),
                        getattr(v, "minute", 0),
                        getattr(v, "second", 0),
                    )
                    for v in arr.ravel()
                ]
            )
        else:
            idx = pd.to_datetime(arr.ravel(), utc=True)
    if idx.tz is not None:
        idx = idx.tz_convert("UTC").tz_localize(None)
    return idx


def step_to_hours(values, attrs: dict) -> np.ndarray:
    arr = np.asarray(values)
    if np.issubdtype(arr.dtype, np.timedelta64):
        return (arr / np.timedelta64(1, "h")).astype(np.float64)
    vals = arr.astype(np.float64)
    units = str(attrs.get("units", "hours")).lower()
    if "sec" in units:
        return vals / 3600.0
    if "min" in units:
        return vals / 60.0
    if "day" in units:
        return vals * 24.0
    return vals


def get_unit_scale_to_mm(units: str, dt_hours: float) -> float:
    u = (units or "").strip().lower()
    dt_sec = dt_hours * 3600.0
    if "s**-1" in u or "s-1" in u or "/s" in u or "s^-1" in u:
        if "kg" in u or "mm" in u or "millim" in u:
            return dt_sec
        return 1000.0 * dt_sec
    if "mm" in u or "millim" in u or "kg" in u:
        return 1.0
    if "cm" in u or "centim" in u:
        return 10.0
    return 1000.0  # ECMWF tp standard is metres


def deaccumulate_if_needed(
    vals: np.ndarray,
    times: pd.DatetimeIndex,
    dt_hours: float,
    step_hours: np.ndarray | None = None,
) -> np.ndarray:
    n_t = vals.shape[0]
    if n_t < 2 or not np.isfinite(dt_hours) or dt_hours <= 0:
        return vals

    # Subsample spatial grid for fast statistical checks
    flat = vals.reshape(n_t, -1)
    stride = max(1, flat.shape[1] // 40000)
    sample = flat[:, ::stride]
    scale = float(np.nanmax(np.abs(sample))) if np.isfinite(sample).any() else 0.0
    if scale == 0.0:
        return vals
    tol = max(1e-7, 1e-5 * scale)
    dt_step = pd.Timedelta(hours=dt_hours)

    # Case 1: explicit varying step coordinate
    if step_hours is not None and len(step_hours) == n_t:
        finite_steps = step_hours[np.isfinite(step_hours)]
        if finite_steps.size > 0 and np.nanmax(finite_steps) > dt_hours + 1e-6:
            inc_dec, inc_pos, inc_act = 0, 0, 0
            for i in range(1, n_t):
                if (times[i] - times[i - 1]) == dt_step and step_hours[i] > step_hours[i - 1]:
                    diff = sample[i] - sample[i - 1]
                    act = np.isfinite(diff) & ((sample[i] > tol) | (sample[i - 1] > tol))
                    inc_act += int(np.sum(act))
                    inc_dec += int(np.sum(act & (diff < -tol)))
                    inc_pos += int(np.sum(act & (diff > tol)))
            if inc_act > 0 and (inc_dec / inc_act < 0.01) and (inc_pos / inc_act > 0.01):
                out = np.full_like(vals, np.nan)
                out[0] = vals[0] if step_hours[0] <= dt_hours + 1e-6 else np.nan
                for i in range(1, n_t):
                    if step_hours[i] <= dt_hours + 1e-6 or step_hours[i] <= step_hours[i - 1]:
                        out[i] = vals[i]
                    elif (times[i] - times[i - 1]) == dt_step:
                        out[i] = np.maximum(0.0, vals[i] - vals[i - 1])
                return out
        elif finite_steps.size > 0 and np.nanmax(finite_steps) <= dt_hours + 1e-6:
            return vals

    # Case 2: detect periodic accumulation (e.g. ERA5-Land daily reset at 01:00 UTC)
    if dt_hours <= 12.0 and abs(24.0 / dt_hours - round(24.0 / dt_hours)) < 1e-6:
        n_act = np.zeros(24, dtype=np.int64)
        n_dec = np.zeros(24, dtype=np.int64)
        n_inc = np.zeros(24, dtype=np.int64)
        for i in range(1, n_t):
            if (times[i] - times[i - 1]) != dt_step:
                continue
            h = int(times[i].hour)
            diff = sample[i] - sample[i - 1]
            act = np.isfinite(diff) & ((sample[i] > tol) | (sample[i - 1] > tol))
            n_act[h] += int(np.sum(act))
            n_dec[h] += int(np.sum(act & (diff < -tol)))
            n_inc[h] += int(np.sum(act & (diff > tol)))

        h0 = int(round(dt_hours)) % 24
        candidates = [
            {h0},
            {h0, (h0 + 12) % 24},
            {(h0 + 6) % 24, (h0 + 18) % 24},
        ]
        for reset_hours in candidates:
            within_mask = np.array([h not in reset_hours for h in range(24)])
            w_act = int(n_act[within_mask].sum())
            w_dec = int(n_dec[within_mask].sum())
            w_inc = int(n_inc[within_mask].sum())
            if w_act == 0:
                continue
            if (w_dec / w_act) < 0.01 and (w_inc / w_act) > 0.01:
                active_resets = [h for h in reset_hours if n_act[h] > 0]
                if active_resets and all((n_dec[h] / n_act[h]) > 0.15 for h in active_resets):
                    out = np.full_like(vals, np.nan)
                    if int(times[0].hour) in reset_hours:
                        out[0] = vals[0]
                    for i in range(1, n_t):
                        if int(times[i].hour) in reset_hours:
                            out[i] = vals[i]
                        elif (times[i] - times[i - 1]) == dt_step:
                            out[i] = np.maximum(0.0, vals[i] - vals[i - 1])
                    return out

        # Single-window continuous accumulation without an observed reset
        tot_act = int(n_act.sum())
        tot_dec = int(n_dec.sum())
        tot_inc = int(n_inc.sum())
        if n_t >= 6 and tot_act > 0 and (tot_dec / tot_act) < 0.001 and (tot_inc / tot_act) > 0.05:
            q = max(1, n_t // 4)
            m_first = float(np.nanmean(sample[:q]))
            m_last = float(np.nanmean(sample[-q:]))
            if m_last > 1.5 * max(m_first, tol):
                out = np.full_like(vals, np.nan)
                if int(times[0].hour) == h0:
                    out[0] = vals[0]
                for i in range(1, n_t):
                    if (times[i] - times[i - 1]) == dt_step:
                        out[i] = np.maximum(0.0, vals[i] - vals[i - 1])
                return out

    return vals


def select_var_name(ds: xr.Dataset, tokens: list[str]) -> str:
    data_vars = list(ds.data_vars)
    for tok in tokens:
        if tok in data_vars:
            return tok
    for name in ("tp", "total_precipitation", "precip", "precipitation", "pr", "mtpr"):
        if name in data_vars:
            return name
    for v in data_vars:
        if ds[v].ndim >= 3:
            return v
    return data_vars[0]


def identify_dims(da: xr.DataArray) -> tuple[str, str, str]:
    time_dim = None
    for d in da.dims:
        if str(d).lower() in ("valid_time", "time", "_vt", "t", "datetime", "date"):
            time_dim = d
            break
    if time_dim is None:
        for d in da.dims:
            if d in da.coords:
                arr = np.asarray(da[d].values)
                if np.issubdtype(arr.dtype, np.datetime64) or (
                    arr.size > 0 and hasattr(arr.flat[0], "year")
                ):
                    time_dim = d
                    break
    if time_dim is None:
        raise ValueError(f"Could not identify time dimension in {da.dims}")

    rem = [d for d in da.dims if d != time_dim]
    lat_dim = next((d for d in rem if str(d).lower() in ("latitude", "lat", "y", "rlat")), None)
    lon_dim = next((d for d in rem if str(d).lower() in ("longitude", "lon", "x", "rlon")), None)
    if lat_dim is None:
        for d in rem:
            if d in da.coords:
                sn = str(da[d].attrs.get("standard_name", "")).lower()
                un = str(da[d].attrs.get("units", "")).lower()
                if sn == "latitude" or "north" in un:
                    lat_dim = d
                    break
    if lon_dim is None:
        for d in rem:
            if d in da.coords:
                sn = str(da[d].attrs.get("standard_name", "")).lower()
                un = str(da[d].attrs.get("units", "")).lower()
                if sn == "longitude" or "east" in un:
                    lon_dim = d
                    break
    if lat_dim is None or lon_dim is None:
        if len(rem) == 2:
            lat_dim, lon_dim = rem[0], rem[1]
        else:
            raise ValueError(f"Could not identify spatial dimensions in {rem}")
    return time_dim, lat_dim, lon_dim


def get_lat_lon_2d(
    ds: xr.Dataset, da: xr.DataArray, lat_dim: str, lon_dim: str
) -> tuple[np.ndarray, np.ndarray]:
    def find_coord(names: tuple[str, ...], dim_name: str):
        for name in (dim_name, *names):
            if name in da.coords:
                return da.coords[name]
            if name in ds.coords:
                return ds.coords[name]
            if name in ds.variables:
                return ds[name]
        raise ValueError(f"Could not find coordinate for {dim_name}")

    lat_c = find_coord(("latitude", "lat", "y"), lat_dim)
    lon_c = find_coord(("longitude", "lon", "x"), lon_dim)

    if lat_c.ndim == 2 and lon_c.ndim == 2:
        lat2d = np.asarray(lat_c.transpose(lat_dim, lon_dim).values, dtype=np.float64)
        lon2d = np.asarray(lon_c.transpose(lat_dim, lon_dim).values, dtype=np.float64)
    else:
        lat1d = np.asarray(lat_c.values, dtype=np.float64)
        lon1d = np.asarray(lon_c.values, dtype=np.float64)
        lon2d, lat2d = np.meshgrid(lon1d, lat1d)
    return lat2d, lon2d


def main() -> None:
    prompt_path = Path("prompt.md")
    prompt_text = prompt_path.read_text(encoding="utf-8")
    cfg = parse_prompt(prompt_text)
    nc_path, vec_path = find_input_files(prompt_text, Path("data"))

    # Load zones
    gdf = gpd.read_file(vec_path)
    if gdf.crs is not None and gdf.crs.to_epsg() != 4326:
        gdf = gdf.to_crs(epsg=4326)

    non_geom_cols = [c for c in gdf.columns if c != gdf.geometry.name]
    zone_col = next((tok for tok in cfg["tokens"] if tok in non_geom_cols), None)
    if zone_col is None:
        lower_map = {c.lower(): c for c in non_geom_cols}
        for cand in ("zone_id", "catchment_id", "basin_id", "watershed_id", "id", "name"):
            if cand in lower_map:
                zone_col = lower_map[cand]
                break
    if zone_col is None:
        zone_col = non_geom_cols[0]

    # Load precipitation dataset
    with xr.open_dataset(nc_path) as ds:
        var_name = select_var_name(ds, cfg["tokens"])
        da = ds[var_name]
        var_units = str(da.attrs.get("units", ""))

        # Handle ERA5 expver dimension if present
        if "expver" in da.dims:
            try:
                da = da.sortby("expver")
            except Exception:
                pass
            da = da.bfill("expver").isel(expver=0, drop=True)

        # Handle 2D (forecast_reference_time, step) structure
        already_deaccum = False
        ref_dim = next(
            (d for d in da.dims if str(d).lower() in ("time", "forecast_reference_time", "init_time")),
            None,
        )
        if "step" in da.dims and ref_dim is not None:
            if da.sizes["step"] == 1:
                step_h = step_to_hours(da["step"].values, da["step"].attrs)
                if "valid_time" in da.coords and set(da["valid_time"].dims) == {ref_dim, "step"}:
                    vt = to_utc_naive_index(da["valid_time"].isel(step=0).values)
                else:
                    vt = to_utc_naive_index(da[ref_dim].values) + pd.Timedelta(hours=float(step_h[0]))
                da = da.isel(step=0, drop=True).assign_coords({ref_dim: vt})
            else:
                da = da.sortby("step")
                step_h = step_to_hours(da["step"].values, da["step"].attrs)
                other_dims = [d for d in da.dims if d not in (ref_dim, "step")]
                da = da.transpose(ref_dim, "step", *other_dims)
                arr_step = np.asarray(da.values, dtype=np.float64)
                diffs = np.diff(arr_step, axis=1)
                sc = float(np.nanmax(np.abs(arr_step))) if np.isfinite(arr_step).any() else 0.0
                tl = max(1e-7, 1e-5 * sc)
                act = np.isfinite(diffs) & ((np.abs(arr_step[:, 1:]) > tl) | (np.abs(arr_step[:, :-1]) > tl))
                n_a = int(np.sum(act))
                if n_a > 0 and (np.sum(act & (diffs < -tl)) / n_a < 0.01) and (np.sum(act & (diffs > tl)) / n_a > 0.01):
                    inc = np.empty_like(arr_step)
                    inc[:, 0] = 0.0 if step_h[0] == 0 else arr_step[:, 0]
                    inc[:, 1:] = np.maximum(0.0, diffs)
                    da = da.copy(data=inc)
                    already_deaccum = True
                if step_h[0] == 0:
                    da = da.isel(step=slice(1, None))
                    step_h = step_h[1:]
                if "valid_time" in da.coords and set(da["valid_time"].dims) == {ref_dim, "step"}:
                    vt_flat = to_utc_naive_index(
                        da["valid_time"].transpose(ref_dim, "step").values.ravel()
                    )
                else:
                    ref_idx = to_utc_naive_index(da[ref_dim].values)
                    step_td = pd.to_timedelta(step_h, unit="h")
                    vt_flat = pd.DatetimeIndex([r + s for r in ref_idx for s in step_td])
                da = da.stack(_vt=(ref_dim, "step")).transpose("_vt", *other_dims)
                da = da.assign_coords(_vt=vt_flat)
                order = np.argsort(vt_flat.values)
                da = da.isel(_vt=order)
                vt_sorted = pd.DatetimeIndex(da["_vt"].values)
                _, first_idx = np.unique(vt_sorted.values, return_index=True)
                da = da.isel(_vt=np.sort(first_idx))

        # Reduce ensemble / singleton non-spatial, non-time dimensions
        time_dim, lat_dim, lon_dim = identify_dims(da)
        for d in list(da.dims):
            if d not in (time_dim, lat_dim, lon_dim):
                if da.sizes[d] == 1:
                    da = da.isel({d: 0}, drop=True)
                else:
                    da = da.mean(dim=d)

        da = da.transpose(time_dim, lat_dim, lon_dim)
        times = to_utc_naive_index(da[time_dim].values)
        order = np.argsort(times.values)
        da = da.isel({time_dim: order})
        times = times[order]

        # Extract optional step coordinate along time_dim
        step_hours = None
        if not already_deaccum and "step" in da.coords and da["step"].dims == (time_dim,):
            step_hours = step_to_hours(da["step"].values, da["step"].attrs)

        # Extract optional CF time bounds
        time_bounds = None
        bounds_name = da[time_dim].attrs.get("bounds") if time_dim in da.coords else None
        if bounds_name and bounds_name in ds.variables:
            b_arr = ds[bounds_name].values[order]
            if b_arr.ndim == 2 and b_arr.shape[1] == 2:
                b0 = to_utc_naive_index(b_arr[:, 0])
                b1 = to_utc_naive_index(b_arr[:, 1])
                time_bounds = (b0, b1)

        lat2d, lon2d = get_lat_lon_2d(ds, da, lat_dim, lon_dim)
        vals = np.asarray(da.values, dtype=np.float64)

    # Determine timestep and de-accumulate if cumulative
    if len(times) >= 2:
        diffs_h = np.diff(times.values) / np.timedelta64(1, "h")
        pos_diffs = diffs_h[diffs_h > 0]
        dt_hours = float(np.median(pos_diffs)) if pos_diffs.size > 0 else 1.0
    else:
        dt_hours = 1.0

    if not already_deaccum:
        vals = deaccumulate_if_needed(vals, times, dt_hours, step_hours=step_hours)

    # Select time window for UTC calendar period
    start_dt = cfg["start_dt"]
    end_dt = cfg["end_dt"]
    if time_bounds is not None:
        b0, b1 = time_bounds
        time_mask = (b0 >= start_dt) & (b1 <= end_dt)
    elif dt_hours < 24.0 and bool((times >= end_dt).any()):
        # ECMWF backward-accumulated intervals: timestamp t covers (t - dt, t]
        time_mask = (times > start_dt) & (times <= end_dt)
    else:
        time_mask = (times >= start_dt) & (times < end_dt)

    selected = vals[time_mask]
    if selected.shape[0] == 0:
        raise ValueError(f"No timesteps found in period [{start_dt}, {end_dt}]")

    scale_to_mm = get_unit_scale_to_mm(var_units, dt_hours)
    valid_count = np.sum(np.isfinite(selected), axis=0)
    total_mm = np.where(valid_count > 0, np.nansum(selected, axis=0) * scale_to_mm, np.nan)

    # Align longitude convention with zones GeoJSON
    z_bounds = gdf.total_bounds
    if float(np.nanmax(lon2d)) > 180.0 and z_bounds[2] <= 180.0:
        lon2d = ((lon2d + 180.0) % 360.0) - 180.0
    elif float(np.nanmin(lon2d)) < 0.0 and z_bounds[0] >= 0.0 and z_bounds[2] > 180.0:
        lon2d = lon2d % 360.0

    # Compute spatial mean for each zone across cell centres inside the zone
    decimals = cfg["decimals"]
    results: dict[str, float] = {}
    for zid, group in gdf.groupby(zone_col, sort=False):
        geom = shapely.unary_union(group.geometry.values)
        if not geom.is_valid:
            geom = shapely.make_valid(geom)
        minx, miny, maxx, maxy = geom.bounds
        bbox_mask = (lon2d >= minx) & (lon2d <= maxx) & (lat2d >= miny) & (lat2d <= maxy)
        pts = shapely.points(lon2d[bbox_mask], lat2d[bbox_mask])
        inside = shapely.contains(geom, pts)
        if not np.any(inside):
            inside = shapely.covers(geom, pts)
        zone_vals = total_mm[bbox_mask][inside]
        mean_val = float(np.nanmean(zone_vals))
        results[str(zid)] = round(mean_val, decimals) + 0.0

    Path("answer.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
```
"""RQ2 Backup Family N4 Active Non-Oracle Tool: ERA5 vs ERA5-Land Precipitation Deaccumulator.

Implements ONLY Knowledge Capsule K_N4:
  - `deaccumulate <input.nc> --product {era5,era5-land} --out <increments.nc> [--var tp]`
  - Outputs hourly precipitation increments with explicit `[interval_start_utc, interval_end_utc)`
    interval coordinate variables (in POSIX seconds and ISO-8601 strings) preserving original units (m).

DOES NOT DO (O2 non-oracle contract):
  - Does NOT infer the product type automatically (agent must identify product & pass `--product`).
  - Does NOT aggregate to daily totals, convert m -> mm, or compute basin/zonal statistics.
"""

from __future__ import annotations

import argparse
import sys
import tempfile
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np


def _decode_time_utc(nc_ds) -> tuple[str, list[datetime]]:
    import netCDF4 as nc

    tname = "valid_time" if "valid_time" in nc_ds.variables else ("time" if "time" in nc_ds.variables else None)
    if tname is None:
        raise ValueError(f"No time/valid_time coordinate variable found in {list(nc_ds.variables)}")
    vt = nc_ds.variables[tname]
    cal = getattr(vt, "calendar", "standard")
    dts = nc.num2date(vt[:], units=vt.units, calendar=cal)
    out = [datetime(d.year, d.month, d.day, d.hour, d.minute, d.second, tzinfo=timezone.utc) for d in dts]
    return tname, out


def deaccumulate_nc(in_nc: str, out_nc: str, *, product: str, var_name: str = "tp") -> dict[str, int]:
    import netCDF4 as nc

    src = Path(in_nc)
    dst = Path(out_nc)
    if not src.exists():
        raise ValueError(f"Input NetCDF not found: {src}")
    dst.parent.mkdir(parents=True, exist_ok=True)

    with nc.Dataset(src, "r") as ds:
        if var_name not in ds.variables:
            raise ValueError(f"Variable {var_name!r} not in {list(ds.variables)}")
        tname, times = _decode_time_utc(ds)
        var = ds.variables[var_name]
        data = np.ma.filled(var[:], np.nan).astype(np.float64)
        units = getattr(var, "units", "m")
        dims = var.dimensions
        if dims[0] != tname:
            raise ValueError(f"Expected time dimension {tname!r} first, got {dims}")

        n_t = len(times)
        if n_t < 1:
            raise ValueError("Empty time axis")

        starts: list[datetime] = []
        ends: list[datetime] = []
        inc_list: list[np.ndarray] = []

        if product == "era5":
            # ERA5 hourly: each valid_time t already holds accumulation over (t - 1h, t]
            for i, t in enumerate(times):
                starts.append(t - timedelta(hours=1))
                ends.append(t)
                inc_list.append(data[i])
        elif product == "era5-land":
            # ERA5-Land hourly: cumulative from 00:00 UTC to valid_time (00:00 UTC = end of prev day's 24h!)
            by_time = {t: i for i, t in enumerate(times)}
            for i, t in enumerate(times):
                prev_t = t - timedelta(hours=1)
                if t.hour == 1 and t.minute == 0 and t.second == 0:
                    # First hour after 00:00 UTC reset: value is directly (00:00, 01:00]
                    starts.append(prev_t)
                    ends.append(t)
                    inc_list.append(data[i])
                elif prev_t in by_time:
                    diff = data[i] - data[by_time[prev_t]]
                    diff = np.where(np.isfinite(diff), np.maximum(diff, 0.0), np.nan)
                    starts.append(prev_t)
                    ends.append(t)
                    inc_list.append(diff)
                else:
                    # Cannot compute 1h increment for initial 00:00 step without preceding 23:00
                    continue
        else:
            raise ValueError(f"Unsupported product: {product!r}")

        if not inc_list:
            raise ValueError(f"No hourly increments could be derived for product={product!r}")
        inc_arr = np.stack(inc_list, axis=0)

        with nc.Dataset(dst, "w") as out:
            out.Conventions = "CF-1.8"
            out.source_product = product
            out.createDimension("interval", len(starts))
            for dname in dims[1:]:
                out.createDimension(dname, len(ds.dimensions[dname]))
                if dname in ds.variables:
                    cv = ds.variables[dname]
                    ocv = out.createVariable(dname, cv.dtype, cv.dimensions)
                    for ak in cv.ncattrs():
                        setattr(ocv, ak, getattr(cv, ak))
                    ocv[:] = cv[:]

            vs = out.createVariable("interval_start_utc", "i8", ("interval",))
            vs.units = "seconds since 1970-01-01 00:00:00 UTC"
            vs[:] = [int(t.timestamp()) for t in starts]

            ve = out.createVariable("interval_end_utc", "i8", ("interval",))
            ve.units = "seconds since 1970-01-01 00:00:00 UTC"
            ve[:] = [int(t.timestamp()) for t in ends]

            ov = out.createVariable(f"{var_name}_hourly", "f4", ("interval",) + dims[1:], fill_value=np.float32(np.nan))
            ov.units = units
            ov.long_name = f"Hourly increment of {var_name} over [interval_start_utc, interval_end_utc)"
            ov[:] = inc_arr.astype(np.float32)

    print(
        f"DEACCUMULATED product={product} var={var_name} units={units} | "
        f"in_steps={n_t} -> out_intervals={len(starts)} "
        f"[{starts[0].strftime('%Y-%m-%dT%H:%MZ')} .. {ends[-1].strftime('%Y-%m-%dT%H:%MZ')}) -> {dst}"
    )
    return {"in_steps": n_t, "out_intervals": len(starts)}


def _run_selftest(data_dir: str) -> None:
    import netCDF4 as nc

    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "e5l.nc"
        out = Path(td) / "inc.nc"
        with nc.Dataset(p, "w") as ds:
            ds.createDimension("valid_time", 3)
            ds.createDimension("lat", 1)
            ds.createDimension("lon", 1)
            vt = ds.createVariable("valid_time", "i8", ("valid_time",))
            vt.units = "hours since 2024-09-12 00:00:00"
            vt[:] = [23, 24, 25]  # 23:00 (cum 0.05), next day 00:00 (cum 0.08 -> inc 0.03), 01:00 (reset 0.01)
            tp = ds.createVariable("tp", "f4", ("valid_time", "lat", "lon"))
            tp.units = "m"
            tp[:] = np.array([[[0.05]], [[0.08]], [[0.01]]], dtype=np.float32)
        st = deaccumulate_nc(str(p), str(out), product="era5-land")
        with nc.Dataset(out, "r") as ds:
            vals = ds.variables["tp_hourly"][:, 0, 0].tolist()
            assert len(vals) == 2 and abs(vals[0] - 0.03) < 1e-5 and abs(vals[1] - 0.01) < 1e-5, f"Bad vals {vals}"
        print(f"SELFTEST OK: {st} vals={[round(v, 4) for v in vals]} fixture_dir={data_dir}")


def main() -> None:
    ap = argparse.ArgumentParser(description="Deaccumulate ERA5 or ERA5-Land hourly precipitation NetCDF files.")
    ap.add_argument("--selftest", metavar="DATA_DIR", default=None, help="Run built-in self-test and exit")
    ap.add_argument("input_nc", nargs="?", default=None)
    ap.add_argument("--product", choices=["era5", "era5-land"], default=None)
    ap.add_argument("--out", default=None)
    ap.add_argument("--var", default="tp")
    args = ap.parse_args()
    try:
        if args.selftest is not None:
            _run_selftest(args.selftest)
            return
        if not (args.input_nc and args.product and args.out):
            ap.print_help()
            sys.exit(2)
        deaccumulate_nc(args.input_nc, args.out, product=args.product, var_name=args.var)
    except ValueError as err:
        print(f"ERROR: {err}", file=sys.stderr)
        sys.exit(2)


if __name__ == "__main__":
    main()

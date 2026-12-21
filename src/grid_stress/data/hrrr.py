"""Download HRRR weather forecasts and interpolate them to our weather points.

Pipeline step 1b. Source: NOAA HRRR on AWS Open Data (free, no account), via Herbie.
For each day we take the one HRRR run our 10:00 Central forecast may use (the newest
48-hour run already published, see `issue_cycle`), download only the fields listed in
configs/data.yaml for the lead times our horizons need, and immediately reduce each
1799 x 1059 CONUS field to the handful of weather points. GRIB files are deleted as soon
as they are read. Output: one small Parquet file per day, one row per (lead, point).

Runs on GitHub Actions (.github/workflows/hrrr.yml), so bulk data never touches a laptop.

Usage:
    uv run python -m grid_stress.data.hrrr --pilot
    uv run python -m grid_stress.data.hrrr --start 2021-01-01 --end 2021-01-31 --bundle
"""

import argparse
import time
from concurrent.futures import ProcessPoolExecutor
from datetime import date, timedelta
from itertools import repeat
from pathlib import Path

import numpy as np
import pandas as pd
import pyproj
import xarray as xr

from grid_stress.config import DataConfig, WeatherPoint, load_data_config, load_model_config

# GRIB "shapeOfTheEarth = 6": HRRR treats the Earth as a sphere with this radius.
EARTH_RADIUS_M = 6_371_229.0


def issue_time_utc(day: date, issue_hour_local: int, timezone: str) -> pd.Timestamp:
    """The forecast issue time for `day` (e.g. 10:00 Central) in UTC; moves with DST."""
    local = pd.Timestamp(day).replace(hour=issue_hour_local).tz_localize(timezone)
    return local.tz_convert("UTC")


def issue_cycle(issue_time: pd.Timestamp, long_run_cycles: list[int], lag_h: int) -> pd.Timestamp:
    """Start time of the newest 48-hour HRRR run already published at `issue_time`.

    A run started at hour c is usable from c + lag. Only the runs in `long_run_cycles`
    reach 48 h, which our 15-38 h horizons need.
    """
    newest_usable = (issue_time - pd.Timedelta(hours=lag_h)).floor("h")
    candidates = pd.date_range(newest_usable - pd.Timedelta(hours=23), newest_usable, freq="h")
    long_runs = candidates[candidates.hour.isin(long_run_cycles)]
    return long_runs.max()


def leads_for_day(
    day: date, config: DataConfig, horizons_h: list[int], issue_hour: int
) -> tuple[pd.Timestamp, list[int]]:
    """(cycle, leads) for one day: lead = valid time - cycle start, for each horizon."""
    issue_time = issue_time_utc(day, issue_hour, config.ercot.timezone)
    cycle = issue_cycle(issue_time, config.hrrr.long_run_cycles_utc, config.hrrr.availability_lag_h)
    offset_h = int((issue_time - cycle) / pd.Timedelta(hours=1))
    return cycle, [offset_h + h for h in horizons_h]


def hrrr_projection(attrs: dict) -> pyproj.Proj:
    """HRRR's Lambert conformal map projection, read from the GRIB metadata."""
    return pyproj.Proj(
        proj="lcc",
        lat_1=attrs["GRIB_Latin1InDegrees"],
        lat_2=attrs["GRIB_Latin2InDegrees"],
        lat_0=attrs["GRIB_LaDInDegrees"],
        lon_0=attrs["GRIB_LoVInDegrees"],
        R=EARTH_RADIUS_M,
    )


def interpolate_to_points(field: xr.DataArray, lats: np.ndarray, lons: np.ndarray) -> np.ndarray:
    """Bilinearly interpolate one HRRR field to our points.

    HRRR's grid is regular in projected metres (x, y), not in latitude/longitude.
    So we give x and y coordinates in metres, convert our points to the same metres,
    and let xarray interpolate linearly along x and y (= bilinear).
    """
    attrs = field.attrs
    proj = hrrr_projection(attrs)

    first_lon = (attrs["GRIB_longitudeOfFirstGridPointInDegrees"] + 180) % 360 - 180
    x0, y0 = proj(first_lon, attrs["GRIB_latitudeOfFirstGridPointInDegrees"])
    field = field.assign_coords(
        x=x0 + np.arange(field.sizes["x"]) * attrs["GRIB_DxInMetres"],
        y=y0 + np.arange(field.sizes["y"]) * attrs["GRIB_DyInMetres"],
    )

    target_x, target_y = proj(lons, lats)
    points = field.interp(
        x=xr.DataArray(target_x, dims="point"),
        y=xr.DataArray(target_y, dims="point"),
        method="linear",
    )
    return points.values.astype("float32")


def rotate_to_earth(
    u: np.ndarray, v: np.ndarray, lons: np.ndarray, attrs: dict
) -> tuple[np.ndarray, np.ndarray]:
    """Turn grid-relative U/V into true east/north components.

    On a Lambert conformal map, "up" on the grid is not exactly north; the angle
    between them grows with distance from the central longitude (LoV).
    """
    cone = np.sin(np.radians(attrs["GRIB_Latin1InDegrees"]))
    lov = (attrs["GRIB_LoVInDegrees"] + 180) % 360 - 180
    angle = cone * np.radians(lons - lov)
    u_east = np.cos(angle) * u + np.sin(angle) * v
    v_north = -np.sin(angle) * u + np.cos(angle) * v
    return u_east.astype("float32"), v_north.astype("float32")


def fetch_lead(cycle: pd.Timestamp, lead: int, config: DataConfig) -> pd.DataFrame:
    """All configured fields for one HRRR run and lead time, one row per weather point."""
    from herbie import Herbie  # imported here so worker processes load it themselves

    hrrr = config.hrrr
    herbie = Herbie(
        cycle.tz_localize(None),  # Herbie expects naive UTC times
        model=hrrr.model,
        product=hrrr.product,
        fxx=lead,
        priority=[hrrr.source],
        save_dir=config.paths.herbie_cache,
        verbose=False,
    )
    points: list[WeatherPoint] = config.weather_points
    lats = np.array([point.lat for point in points])
    lons = np.array([point.lon for point in points])

    values = {}
    for name, search in hrrr.variables.items():
        ds = herbie.xarray(search, remove_grib=True)  # GRIB deleted right after reading
        field = ds[next(iter(ds.data_vars))]
        values[name] = interpolate_to_points(field, lats, lons)
        grid_attrs = field.attrs

    for u_name, v_name in hrrr.wind_pairs:
        values[u_name], values[v_name] = rotate_to_earth(
            values[u_name], values[v_name], lons, grid_attrs
        )

    return pd.DataFrame(
        {
            "cycle_time": cycle,
            "lead_h": lead,
            "valid_time": cycle + pd.Timedelta(hours=lead),
            "point": [point.name for point in points],
            **values,
        }
    )


def _fetch_or_none(cycle: pd.Timestamp, lead: int, config: DataConfig) -> pd.DataFrame | None:
    """Like fetch_lead, but retries brief network errors, and a lead that still fails
    (e.g. missing from the archive) is reported and skipped instead of stopping."""
    for attempt in range(1, config.hrrr.download_retries + 1):
        try:
            return fetch_lead(cycle, lead, config)
        except Exception as error:  # network and archive problems raise many error types
            last_error = error
            time.sleep(attempt * 5)  # wait a bit longer after each failure
    print(f"  skipped {cycle:%Y-%m-%d %H}Z f{lead:02d}: {last_error}", flush=True)
    return None


def fetch_day(day: date, config: DataConfig, horizons_h: list[int], issue_hour: int) -> None:
    """All leads of the run used on `day`, saved as one Parquet file (skipped if saved)."""
    out_path = config.paths.raw_hrrr / f"{day:%Y-%m-%d}.parquet"
    if out_path.exists():
        return

    cycle, leads = leads_for_day(day, config, horizons_h, issue_hour)
    with ProcessPoolExecutor(max_workers=config.hrrr.download_workers) as pool:
        results = pool.map(_fetch_or_none, repeat(cycle), leads, repeat(config))
        frames = [frame for frame in results if frame is not None]

    if not frames:
        # Every lead failed (e.g. the internet dropped): write nothing, so the next
        # run of this script fetches the day again instead of keeping an empty file.
        print(f"  no data at all for {day}; skipped, re-run later", flush=True)
        return
    out_path.parent.mkdir(parents=True, exist_ok=True)
    pd.concat(frames, ignore_index=True).to_parquet(out_path, index=False)


def bundle_days(start: date, end: date, config: DataConfig) -> Path:
    """Combine the daily files of a date range into one file: the unit uploaded to the
    GitHub Release (a release holds at most 1000 files, so daily files would not fit)."""
    days = pd.date_range(start, end, freq="D").date
    paths = [config.paths.raw_hrrr / f"{day:%Y-%m-%d}.parquet" for day in days]
    frames = [pd.read_parquet(path) for path in paths if path.exists()]
    out_path = config.paths.raw_hrrr / "bundles" / f"hrrr_{start}_{end}.parquet"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    pd.concat(frames, ignore_index=True).to_parquet(out_path, index=False)
    print(f"bundle {out_path.name}: {len(frames)} of {len(days)} days", flush=True)
    return out_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--pilot", action="store_true", help="only the first pilot_days")
    parser.add_argument("--start", type=date.fromisoformat, help="default: dates.start")
    parser.add_argument("--end", type=date.fromisoformat, help="default: dates.end")
    parser.add_argument("--bundle", action="store_true", help="combine days into one file")
    args = parser.parse_args()

    config = load_data_config()
    target = load_model_config().target
    start = args.start or config.dates.start
    end = args.end or config.dates.end
    if args.pilot:
        end = start + timedelta(days=config.dates.pilot_days - 1)

    for day in pd.date_range(start, end, freq="D").date:
        began = time.perf_counter()
        fetch_day(day, config, target.horizons_h, target.issue_hour_local)
        print(f"HRRR {day}: {time.perf_counter() - began:.0f} s", flush=True)

    if args.bundle:
        bundle_days(start, end, config)


if __name__ == "__main__":
    main()

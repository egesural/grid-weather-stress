"""Align ERCOT actuals, ERCOT's forecasts and HRRR weather on (issue_time, horizon).

Pipeline step 1c. One row per daily forecast (issued at 10:00 Central) and horizon
(15-38 h = every hour of the next operating day). Each row holds:
- the target: net load = load - wind - solar for the hour ending at valid_time,
- the benchmark: ERCOT's own net load forecast from its newest publication at issue time,
- the HRRR weather valid at valid_time, from the run that was published at issue time.
Hourly values are indexed by hour END (ERCOT labels hours by their start; we shift).

Usage:
    uv run python -m grid_stress.data.build_dataset
"""

from pathlib import Path

import numpy as np
import pandas as pd

from grid_stress.config import DataConfig, Target, load_data_config, load_model_config
from grid_stress.data.hrrr import issue_cycle, issue_time_utc

HOUR = pd.Timedelta(hours=1)


def read_folder(folder: Path) -> pd.DataFrame:
    """All Parquet files in a folder as one table (publications can repeat across files)."""
    frames = [pd.read_parquet(path) for path in sorted(folder.glob("*.parquet"))]
    return pd.concat(frames, ignore_index=True).drop_duplicates()


def to_hour_end(report: pd.DataFrame) -> pd.DataFrame:
    """ERCOT's hour starting at 00:00 becomes the hour ending at 01:00 (column `time`)."""
    report = report.copy()
    report["time"] = report.pop("interval_start") + HOUR
    return report


def drop_corrupt_values(report: pd.DataFrame, max_plausible_mw: float) -> pd.DataFrame:
    """Remove wind/solar values from publications that are visibly broken.

    - A publication listing the same hour twice has scrambled hours: drop all of it.
    - A publication with an impossible measurement: ignore all its measurements, because
      its smaller values are inflated too. Its forecasts are fine and are kept.
    Every hour appears in ~48 publications, so good values remain.
    """
    repeated = report.duplicated(["publish_time", "time"])
    scrambled = report.loc[repeated, "publish_time"].unique()
    report = report[~report["publish_time"].isin(scrambled)].copy()
    highest = report.groupby("publish_time")["gen_mw"].transform("max")
    report.loc[highest > max_plausible_mw, "gen_mw"] = np.nan
    return report


def latest_actual(report: pd.DataFrame) -> pd.Series:
    """Final measured wind/solar per hour: the latest published non-missing value."""
    measured = report.dropna(subset=["gen_mw"]).sort_values("publish_time")
    return measured.groupby("time")["gen_mw"].last()


def actual_net_load(load: pd.DataFrame, wind: pd.DataFrame, solar: pd.DataFrame) -> pd.DataFrame:
    """Hourly load, wind, solar and net load (MW), indexed by hour end."""
    actuals = pd.DataFrame(
        {
            "load_mw": load.groupby("time")["load_mw"].last(),
            "wind_mw": latest_actual(wind),
            "solar_mw": latest_actual(solar),
        }
    )
    actuals["net_load_mw"] = actuals["load_mw"] - actuals["wind_mw"] - actuals["solar_mw"]
    return actuals.astype("float32")


def read_ercot(config: DataConfig) -> tuple[pd.DataFrame, dict[str, pd.DataFrame]]:
    """Measured values per hour, and the cleaned reports, from the raw ERCOT folder."""
    reports = {
        name: to_hour_end(read_folder(config.paths.raw_ercot / name))
        for name in ("load", "wind", "solar", "load_forecast")
    }
    for name in ("wind", "solar"):
        reports[name] = drop_corrupt_values(reports[name], config.ercot.max_plausible_mw)
    actuals = actual_net_load(reports["load"], reports["wind"], reports["solar"])
    bad_hours = actuals.index.isin(pd.to_datetime(config.ercot.bad_hours, utc=True))
    actuals.loc[bad_hours, ["wind_mw", "solar_mw", "net_load_mw"]] = np.nan
    return actuals, reports


def forecast_rows(days: list, config: DataConfig, target: Target) -> pd.DataFrame:
    """One row per (issue_time, horizon), with the target hour and the HRRR run allowed."""
    hrrr = config.hrrr
    issue_times = [
        issue_time_utc(day, target.issue_hour_local, config.ercot.timezone) for day in days
    ]
    cycles = [
        issue_cycle(t, hrrr.long_run_cycles_utc, hrrr.availability_lag_h) for t in issue_times
    ]
    rows = pd.DataFrame(
        [(t, c, h) for t, c in zip(issue_times, cycles, strict=True) for h in target.horizons_h],
        columns=["issue_time", "cycle_time", "horizon_h"],
    )
    rows["valid_time"] = rows["issue_time"] + rows["horizon_h"] * HOUR
    return rows


def newest_forecast(report: pd.DataFrame, rows: pd.DataFrame) -> pd.Series:
    """ERCOT's forecast for each row's valid_time from its newest publication <= issue_time.

    Step 1 finds, per issue time, the newest publication already out (merge_asof looks
    backwards only, so later publications can never be picked). Step 2 reads that
    publication's value for the row's hour.
    """
    publications = pd.DataFrame({"publish_time": report["publish_time"].unique()})
    issues = pd.DataFrame({"issue_time": rows["issue_time"].unique()})
    newest = pd.merge_asof(
        issues.sort_values("issue_time"),
        publications.sort_values("publish_time"),
        left_on="issue_time",
        right_on="publish_time",
        direction="backward",
    )
    picked = rows.merge(newest, on="issue_time", how="left")
    values = report.rename(columns={"time": "valid_time"})[
        ["publish_time", "valid_time", "forecast_mw"]
    ].drop_duplicates(subset=["publish_time", "valid_time"])
    picked = picked.merge(values, on=["publish_time", "valid_time"], how="left")
    return picked["forecast_mw"]


def ercot_net_load(reports: dict[str, pd.DataFrame], rows: pd.DataFrame) -> np.ndarray:
    """ERCOT's own net load forecast for each row, as published at issue time."""
    load, wind, solar = (
        newest_forecast(reports[name], rows) for name in ("load_forecast", "wind", "solar")
    )
    return (load - wind - solar).values


def weather_wide(hrrr: pd.DataFrame) -> pd.DataFrame:
    """One row per (cycle_time, valid_time); columns like t2m_houston, dswrf_far_west."""
    variables = [
        c for c in hrrr.columns if c not in ("cycle_time", "lead_h", "valid_time", "point")
    ]
    wide = hrrr.pivot(index=["cycle_time", "valid_time"], columns="point", values=variables)
    wide.columns = [f"{variable}_{point}" for variable, point in wide.columns]
    return wide.reset_index()


def build_dataset(
    actuals: pd.DataFrame, reports: dict[str, pd.DataFrame], hrrr: pd.DataFrame, rows: pd.DataFrame
) -> pd.DataFrame:
    """Join target, ERCOT benchmark and weather onto the forecast rows."""
    data = rows.copy()
    data["net_load_mw"] = data["valid_time"].map(actuals["net_load_mw"])
    data["ercot_net_load_mw"] = ercot_net_load(reports, rows)
    # What a wind farm would sell day-ahead (backtest only, never a model input).
    data["ercot_wind_mw"] = newest_forecast(reports["wind"], rows).values
    # Only the run allowed at issue time (cycle_time) can match: later runs never join.
    return data.merge(weather_wide(hrrr), on=["cycle_time", "valid_time"], how="left")


def main() -> None:
    config = load_data_config()
    actuals, reports = read_ercot(config)
    hrrr = read_folder(config.paths.raw_hrrr / "bundles")

    days = pd.date_range(config.dates.start, config.dates.end, freq="D").date
    rows = forecast_rows(days, config, load_model_config().target)
    data = build_dataset(actuals, reports, hrrr, rows)
    data = data.dropna(subset=["net_load_mw"])  # e.g. days beyond the downloaded range

    config.paths.processed.mkdir(parents=True, exist_ok=True)
    actuals.to_parquet(config.paths.processed / "actuals.parquet")
    data.to_parquet(config.paths.processed / "dataset.parquet", index=False)
    print(f"dataset: {len(data)} rows, {data['issue_time'].nunique()} issue days", flush=True)


if __name__ == "__main__":
    main()

"""Collect what the live forecast needs, using only data published by issue time.

Live step 2. ERCOT's public website needs no key, but keeps wind and solar reports for only
about a week. The model also uses the best wind and solar hour of the last 30 days (the
size of the fleet), so a small file remembers the highest hour of every day.
"""

from datetime import date, timedelta

import pandas as pd

from grid_stress.config import DataConfig, LiveInputs, Target
from grid_stress.data.build_dataset import (
    HOUR,
    actual_net_load,
    drop_corrupt_values,
    forecast_rows,
    to_hour_end,
    weather_wide,
)
from grid_stress.data.ercot import clean_load, clean_solar, clean_wind

SOURCES = ["wind_mw", "solar_mw"]


def report_windows(
    issue_time: pd.Timestamp, timezone: str, settings: LiveInputs
) -> list[tuple[pd.Timestamp, pd.Timestamp]]:
    """The hours just before issue time, today and on earlier days: (start, end) pairs."""
    local = issue_time.tz_convert(timezone)
    ends = [local - pd.DateOffset(days=back) for back in range(settings.history_days)]
    return [(end - settings.publication_window_h * HOUR, end) for end in ends]


def download_ercot(
    issue_time: pd.Timestamp, config: DataConfig, settings: LiveInputs
) -> dict[str, pd.DataFrame]:
    """Recent load, wind and solar reports from ERCOT's public website (no key)."""
    from gridstatus import Ercot  # slow import, only when needed

    ercot = Ercot()
    windows = report_windows(issue_time, config.ercot.timezone, settings)
    today = issue_time.tz_convert(config.ercot.timezone).normalize()
    days = [today - pd.DateOffset(days=back) for back in range(1, settings.history_days + 1)]
    load = [ercot.get_load_by_weather_zone(day) for day in days]
    wind = [ercot.get_wind_actual_and_forecast_hourly(start, end=end) for start, end in windows]
    solar = [ercot.get_solar_actual_and_forecast_hourly(start, end=end) for start, end in windows]
    return {
        "load": clean_load(pd.concat(load)),
        "wind": clean_wind(pd.concat(wind)),
        "solar": clean_solar(pd.concat(solar)),
    }


def recent_actuals(
    reports: dict[str, pd.DataFrame], issue_time: pd.Timestamp, config: DataConfig
) -> pd.DataFrame:
    """Hourly load, wind, solar and net load up to last midnight, as known at issue time."""
    timezone = config.ercot.timezone
    renewables = {}
    for name in ("wind", "solar"):
        published = reports[name][reports[name]["publish_time"] <= issue_time]
        renewables[name] = drop_corrupt_values(
            to_hour_end(published), config.ercot.max_plausible_mw
        )
    actuals = actual_net_load(to_hour_end(reports["load"]), **renewables)
    return actuals[actuals.index <= issue_time.tz_convert(timezone).normalize()]


def daily_peaks(actuals: pd.DataFrame, timezone: str) -> pd.DataFrame:
    """Highest wind and solar hour of each full day. An hour belongs to the day it starts in."""
    day = (actuals.index - HOUR).tz_convert(timezone).date
    days = actuals[SOURCES].groupby(day)
    full = days.count().min(axis=1) >= 23  # 23, because the clocks change in spring
    return days.max()[full].rename_axis("day")


def add_older_peaks(
    actuals: pd.DataFrame, peaks: pd.DataFrame, window_h: int, timezone: str
) -> pd.DataFrame:
    """Extend the hourly table back over the whole fleet-size window.

    Each older day gets one wind and one solar value, its highest, placed at noon. The
    features take the maximum of the window, so the hour does not matter.
    """
    end = actuals.index.max()
    hours = pd.date_range(end - (window_h - 1) * HOUR, end, freq="h")
    extended = actuals.reindex(hours)
    older = peaks[~peaks.index.isin(daily_peaks(actuals, timezone).index)]
    noon = (pd.DatetimeIndex(older.index) + 12 * HOUR).tz_localize(timezone).tz_convert("UTC")
    older = older.set_axis(noon)
    older = older[older.index.isin(hours)]
    extended.loc[older.index, SOURCES] = older[SOURCES].astype("float32")
    return extended


def weather_days(day: date, settings: LiveInputs) -> list[date]:
    """Issue days whose weather is needed: today's, and those that covered the known days."""
    return [day - timedelta(days=back) for back in range(settings.history_days + 1, -1, -1)]


def weather_rows(
    days: list[date], hrrr: pd.DataFrame, config: DataConfig, target: Target
) -> pd.DataFrame:
    """One row per (issue_time, horizon) with the weather forecast allowed at that time."""
    rows = forecast_rows(days, config, target)
    return rows.merge(weather_wide(hrrr), on=["cycle_time", "valid_time"], how="left")

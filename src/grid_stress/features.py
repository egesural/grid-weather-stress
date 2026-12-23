"""Turn the aligned dataset into model inputs.

Pipeline step 2a. Input: the (issue_time, horizon) table from data/build_dataset.py plus
measured load, wind and solar. Output: one feature row per forecast hour.

Every feature must be known at issue time (10:00 Central). Weather comes from an HRRR run
already published by then. Measured values are used only up to the end of the previous
day, because ERCOT posts system load once a day. tests/test_leakage.py checks this.
"""

import numpy as np
import pandas as pd
from pandas.tseries.holiday import USFederalHolidayCalendar

from grid_stress.config import DataConfig, Features, ModelConfig

HOUR = pd.Timedelta(hours=1)
KELVIN = 273.15
FULL_SUN = 1000  # W/m2, the standard test condition for solar panels


# ---------- what was known when ----------


def last_known_hour(issue_times: pd.Series, timezone: str, publish_hour: int) -> pd.Series:
    """Newest hour (hour end) whose load, wind and solar are all published at issue time.

    That is midnight at the start of the issue day, or one day earlier if the forecast is
    issued before ERCOT's daily load file comes out.
    """
    local = issue_times.dt.tz_convert(timezone)
    days_back = (local.dt.hour < publish_hour).astype(int)
    # Subtract days on the plain calendar, because a clock-change day is not 24 h long.
    day = local.dt.tz_localize(None).dt.normalize() - pd.to_timedelta(days_back, unit="D")
    return day.dt.tz_localize(timezone).dt.tz_convert("UTC")


def lagged(series: pd.Series, valid_time: pd.Series, known: pd.Series, lag_h: int) -> pd.Series:
    """Value `lag_h` hours before each target hour, or NaN if not published yet.

    The check matters when clocks go back in autumn: 48 h before the target can then
    fall just after midnight of the issue day.
    """
    lag_time = valid_time - lag_h * HOUR
    return lag_time.map(series).where(lag_time <= known)


def recent_same_hour(
    series: pd.Series, valid_time: pd.Series, known: pd.Series, lags_h: list[int]
) -> pd.Series:
    """Mean of the same hour of day over the last known days (missing days are skipped)."""
    lags = [lagged(series, valid_time, known, lag) for lag in lags_h]
    return pd.concat(lags, axis=1).mean(axis=1)


# ---------- feature groups ----------


def weather_features(data: pd.DataFrame, config: DataConfig, base_c: float) -> pd.DataFrame:
    """Temperature and humidity in the cities, wind and sun where the plants are.

    Each point only gives the weather that matters for its kind. Giving the model every
    variable at every point doubled the inputs and did worse in stressed hours.
    """
    columns = {}
    for point in config.weather_points:
        name = point.name
        if point.kind == "load":
            columns[f"temp_{name}"] = data[f"t2m_{name}"] - KELVIN
            columns[f"dewpoint_{name}"] = data[f"d2m_{name}"] - KELVIN
        elif point.kind == "wind":
            columns[f"wind80_{name}"] = np.hypot(data[f"u80_{name}"], data[f"v80_{name}"])
        else:
            columns[f"sun_{name}"] = data[f"dswrf_{name}"]
            columns[f"cloud_{name}"] = data[f"tcc_{name}"]
    features = pd.DataFrame(columns)

    cities = [point.name for point in config.weather_points if point.kind == "load"]
    city_temp = features[[f"temp_{name}" for name in cities]]
    features["temp_cities"] = city_temp.mean(axis=1)
    # Degree hours: how far the cities are above (cooling) or below (heating) mild weather.
    features["cooling_degrees"] = (city_temp - base_c).clip(lower=0).mean(axis=1)
    features["heating_degrees"] = (base_c - city_temp).clip(lower=0).mean(axis=1)
    # Buildings warm up and cool down slowly, so the whole day matters, not just the hour.
    by_day = features["temp_cities"].groupby(data["issue_time"])
    features["temp_cities_day_mean"] = by_day.transform("mean")
    features["temp_cities_day_max"] = by_day.transform("max")
    features["temp_cities_day_min"] = by_day.transform("min")
    return features


def weather_anomalies(
    data: pd.DataFrame, weather: pd.DataFrame, known: pd.Series, config: DataConfig, lags: list[int]
) -> pd.DataFrame:
    """Forecast weather minus the recent same-hour forecasts: how unusual is tomorrow?"""
    points = config.weather_points
    wind = [f"wind80_{point.name}" for point in points if point.kind == "wind"]
    sun = [f"sun_{point.name}" for point in points if point.kind == "solar"]
    summary = pd.DataFrame(
        {
            "temp_cities": weather["temp_cities"],
            "wind80_plants": weather[wind].mean(axis=1),
            "sun_plants": weather[sun].mean(axis=1),
        }
    )
    # On clock-change days two issue days can cover the same hour: keep the earlier forecast.
    first = ~data["valid_time"].duplicated()
    history = summary[first].set_index(data.loc[first, "valid_time"])
    return pd.DataFrame(
        {
            f"{name}_vs_recent": summary[name]
            - recent_same_hour(history[name], data["valid_time"], known, lags)
            for name in summary
        }
    )


def power_features(
    actuals: pd.DataFrame, valid_time: pd.Series, known: pd.Series, config: Features
) -> pd.DataFrame:
    """Recent load, wind and solar, and how much the wind and solar fleet can produce."""
    net_load = actuals["net_load_mw"]
    columns = {
        f"net_load_lag_{lag}h": lagged(net_load, valid_time, known, lag)
        for lag in config.net_load_lags_h
    }
    for name in ("net_load", "load", "wind", "solar"):
        columns[f"{name}_recent"] = recent_same_hour(
            actuals[f"{name}_mw"], valid_time, known, config.recent_lags_h
        )
    columns["net_load_last_day"] = known.map(net_load.rolling(24, min_periods=12).mean())
    columns["load_last_week"] = known.map(actuals["load_mw"].rolling(168, min_periods=84).mean())
    # Texas adds solar and wind farms every month. The best hour of the last weeks tells the
    # model how large the fleet is now, so the same sunshine can mean more solar power.
    window = config.capacity_window_h
    for source in ("wind", "solar"):
        best = actuals[f"{source}_mw"].rolling(window, min_periods=24).max()
        columns[f"{source}_capacity_proxy"] = known.map(best)
    return pd.DataFrame(columns)


def expected_renewables(
    weather: pd.DataFrame, power: pd.DataFrame, data_config: DataConfig, rated_speed: float
) -> pd.DataFrame:
    """Rough wind and solar output (MW): fleet size times what the forecast weather allows."""
    points = data_config.weather_points
    speed = weather[[f"wind80_{point.name}" for point in points if point.kind == "wind"]]
    sun = weather[[f"sun_{point.name}" for point in points if point.kind == "solar"]]
    # Wind power grows with the cube of wind speed until the turbine reaches full power.
    wind_share = ((speed / rated_speed).clip(upper=1) ** 3).mean(axis=1)
    solar_share = sun.mean(axis=1) / FULL_SUN
    return pd.DataFrame(
        {
            "expected_wind": power["wind_capacity_proxy"] * wind_share,
            "expected_solar": power["solar_capacity_proxy"] * solar_share,
        }
    )


def calendar_features(valid_time: pd.Series, timezone: str) -> pd.DataFrame:
    """Hour, season, weekday and holidays of the target hour (Central time)."""
    # Hour ending 24:00 still belongs to the same day, so look at the start of the hour.
    local = (valid_time - HOUR).dt.tz_convert(timezone)
    day = local.dt.tz_localize(None).dt.normalize()
    holidays = USFederalHolidayCalendar().holidays(day.min(), day.max())
    return pd.DataFrame(
        {
            "hour": local.dt.hour,
            "year_sin": np.sin(2 * np.pi * local.dt.dayofyear / 365.25),
            "year_cos": np.cos(2 * np.pi * local.dt.dayofyear / 365.25),
            "weekday": local.dt.dayofweek,
            "is_weekend": (local.dt.dayofweek >= 5).astype(int),
            "is_holiday": day.isin(holidays).astype(int),
        }
    )


def build_features(
    data: pd.DataFrame, actuals: pd.DataFrame, data_config: DataConfig, model_config: ModelConfig
) -> pd.DataFrame:
    """All model inputs, one row per row of `data` (same index)."""
    config, ercot = model_config.features, data_config.ercot
    known = last_known_hour(data["issue_time"], ercot.timezone, ercot.load_publish_hour_local)
    weather = weather_features(data, data_config, config.degree_base_c)
    power = power_features(actuals, data["valid_time"], known, config)
    parts = [
        weather,
        weather_anomalies(data, weather, known, data_config, config.recent_lags_h),
        power,
        expected_renewables(weather, power, data_config, config.rated_wind_speed_ms),
        calendar_features(data["valid_time"], ercot.timezone),
    ]
    return pd.concat(parts, axis=1).astype("float32")

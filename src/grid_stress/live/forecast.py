"""Make tomorrow's forecast and save it, once, before tomorrow begins.

Live step 3, run every day after 10:00 Central. It uses only data published by 10:00, even
when it starts later, and the same feature code as the backtest. A saved forecast is never
changed, and a day without one stays missing.

Usage:
    uv run python -m grid_stress.live.forecast
"""

import logging
from datetime import timedelta

import pandas as pd

from grid_stress.config import (
    DataConfig,
    LiveConfig,
    ModelConfig,
    load_data_config,
    load_live_config,
    load_model_config,
)
from grid_stress.data.hrrr import fetch_day, issue_time_utc
from grid_stress.features import build_features
from grid_stress.live.inputs import (
    add_older_peaks,
    daily_peaks,
    download_ercot,
    recent_actuals,
    weather_days,
    weather_rows,
)
from grid_stress.live.model import LiveModel, read_model
from grid_stress.live.reasons import peak_reasons, save_reasons
from grid_stress.models.regression import predict_quantiles


def check_time(now: pd.Timestamp, issue_time: pd.Timestamp, timezone: str) -> None:
    """A real forecast is made after issue time and before the forecast day begins."""
    if now < issue_time:
        raise SystemExit(f"Too early: the forecast is made after {issue_time:%Y-%m-%d %H:%M} UTC.")
    if now >= issue_time.tz_convert(timezone).normalize() + pd.DateOffset(days=1):
        raise SystemExit("Too late: the forecast day has begun, so this day stays missing.")


def check_complete(features: pd.DataFrame) -> None:
    """Better no forecast (and another try later) than one made from missing data."""
    needed = ["temp_cities", "expected_wind", "expected_solar", "net_load_recent", "load_last_week"]
    missing = features[needed].isna().any()
    if missing.any():
        raise RuntimeError(f"missing input data: {', '.join(missing.index[missing])}")


def make_forecast(
    weather: pd.DataFrame,
    actuals: pd.DataFrame,
    model: LiveModel,
    data_config: DataConfig,
    config: ModelConfig,
) -> pd.DataFrame:
    """P10, P50, P90 and the stress warning for the newest issue time in `weather`."""
    features = build_features(weather, actuals, data_config, config)
    newest = weather["issue_time"] == weather["issue_time"].max()
    features = features.loc[newest, model.feature_names]
    check_complete(features)
    forecast = predict_quantiles(model.models, features, model.shifts, config)
    return weather.loc[newest, ["issue_time", "valid_time"]].assign(
        **forecast,
        stress_threshold_mw=model.stress_threshold_mw,
        stress_warning=forecast["p90"] > model.stress_threshold_mw,
        model_trained_until=model.trained_until,
    )


def update_peaks(actuals: pd.DataFrame, peaks: pd.DataFrame, timezone: str) -> pd.DataFrame:
    """The remembered daily peaks, with the days in `actuals` added or refreshed."""
    return daily_peaks(actuals, timezone).combine_first(peaks).round(0)


def read_peaks(live: LiveConfig) -> pd.DataFrame:
    peaks = pd.read_csv(live.files.renewable_peaks, index_col="day", parse_dates=["day"])
    return peaks.set_axis(peaks.index.date).rename_axis("day")


def main() -> None:
    logging.getLogger("gridstatus").setLevel(logging.WARNING)
    data_config, config, live = load_data_config(), load_model_config(), load_live_config()
    timezone = data_config.ercot.timezone
    today = pd.Timestamp.now(tz=timezone).date()
    issue_time = issue_time_utc(today, config.target.issue_hour_local, timezone)
    out_path = live.files.forecasts / f"{today + timedelta(days=1)}.csv"
    if out_path.exists():
        print(f"{out_path.name} is already saved")
        return
    check_time(pd.Timestamp.now(tz="UTC"), issue_time, timezone)

    reports = download_ercot(issue_time, data_config, live.inputs)
    actuals = recent_actuals(reports, issue_time, data_config)
    peaks = update_peaks(actuals, read_peaks(live), timezone)
    actuals = add_older_peaks(actuals, peaks, config.features.capacity_window_h, timezone)

    days = weather_days(today, live.inputs)
    for day in days:
        fetch_day(day, data_config, config.target.horizons_h, config.target.issue_hour_local)
    paths = [data_config.paths.raw_hrrr / f"{day}.parquet" for day in days]
    hrrr = pd.concat([pd.read_parquet(path) for path in paths if path.exists()])
    weather = weather_rows(days, hrrr, data_config, config.target)

    model = read_model(live.files.model)
    forecast = make_forecast(weather, actuals, model, data_config, config)
    now = pd.Timestamp.now(tz="UTC")
    check_time(now, issue_time, timezone)  # again: the downloads take a while
    live.files.forecasts.mkdir(parents=True, exist_ok=True)
    forecast.assign(created_at=now.floor("s")).round(0).to_csv(out_path, index=False)
    peaks.to_csv(live.files.renewable_peaks)
    print(f"saved {out_path.name}: peak P50 {forecast['p50'].max():,.0f} MW, ", end="")
    print(f"{forecast['stress_warning'].sum()} hours with a stress warning")

    # The forecast is already saved, and a missing explanation must not stop the job from
    # sending it to GitHub.
    try:
        typical = pd.read_csv(live.files.typical, index_col="feature")["average"]
        reasons = peak_reasons(forecast, weather, actuals, model, typical, data_config, config)
        save_reasons(reasons, live.files.reasons / f"{out_path.stem}.json")
    except Exception as error:
        print(f"no reasons saved: {error!r}")


if __name__ == "__main__":
    main()

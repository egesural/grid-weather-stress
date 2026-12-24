"""Check the daily job: replay past days and compare with the backtest.

For each of the newest backtest days this rebuilds what the live job would have had at 10:00
(a week of reports and weather, plus the remembered daily peaks) and forecasts with the
model the backtest used. The two should agree, except where ERCOT later corrected its data.

Usage:
    uv run python -m grid_stress.live.replay
"""

from datetime import date, timedelta

import pandas as pd

from grid_stress.backtest.walk_forward import drop_load_shed
from grid_stress.config import (
    DataConfig,
    LiveConfig,
    ModelConfig,
    load_data_config,
    load_events_config,
    load_live_config,
    load_model_config,
)
from grid_stress.data.build_dataset import read_folder
from grid_stress.data.hrrr import issue_time_utc
from grid_stress.live.forecast import make_forecast, update_peaks
from grid_stress.live.inputs import (
    add_older_peaks,
    daily_peaks,
    recent_actuals,
    report_windows,
    weather_days,
    weather_rows,
)
from grid_stress.live.model import LiveModel, fit_live_model
from grid_stress.models.cv import expanding_window_folds
from grid_stress.models.train import load_inputs


def archived_reports(
    day: date, issue_time: pd.Timestamp, config: DataConfig, live: LiveConfig
) -> dict[str, pd.DataFrame]:
    """The same reports the live job would download on `day`, from the laptop's archive."""
    raw, history = config.paths.raw_ercot, live.inputs.history_days
    # A wind or solar file holds the reports published that day. A load file holds that day's
    # load, which is published the next morning, so today's file is not known yet.
    first_back = {"load": 1, "wind": 0, "solar": 0}
    reports = {}
    for name, first in first_back.items():
        days = [day - timedelta(days=back) for back in range(first, first + history)]
        reports[name] = pd.concat([pd.read_parquet(raw / name / f"{d}.parquet") for d in days])
    windows = report_windows(issue_time, config.ercot.timezone, live.inputs)
    for name in ("wind", "solar"):
        published = reports[name]["publish_time"]
        inside = [published.between(start, end) for start, end in windows]
        reports[name] = reports[name][pd.concat(inside, axis=1).any(axis=1)]
    return reports


def replay(
    days: list[date],
    model: LiveModel,
    all_actuals: pd.DataFrame,
    data_config: DataConfig,
    config: ModelConfig,
    live: LiveConfig,
) -> pd.DataFrame:
    """Live forecasts for past days, one after the other, as the daily job would make them."""
    timezone = data_config.ercot.timezone
    hrrr = read_folder(data_config.paths.raw_hrrr / "bundles")
    before = all_actuals[: issue_time_utc(days[0], 0, timezone)]
    peaks = daily_peaks(before, timezone)
    forecasts = []
    for day in days:
        issue_time = issue_time_utc(day, config.target.issue_hour_local, timezone)
        reports = archived_reports(day, issue_time, data_config, live)
        actuals = recent_actuals(reports, issue_time, data_config)
        peaks = update_peaks(actuals, peaks, timezone)
        actuals = add_older_peaks(actuals, peaks, config.features.capacity_window_h, timezone)
        weather = weather_rows(
            weather_days(day, live.inputs),
            hrrr[hrrr["cycle_time"].between(issue_time - pd.Timedelta(days=10), issue_time)],
            data_config,
            config.target,
        )
        forecasts.append(make_forecast(weather, actuals, model, data_config, config))
    return pd.concat(forecasts)


def main() -> None:
    data_config, config, live = load_data_config(), load_model_config(), load_live_config()
    data, features, actuals = load_inputs(data_config, config)
    data = drop_load_shed(data, load_events_config().events, data_config.ercot.timezone)
    train_rows = expanding_window_folds(data["issue_time"], config.cv)[-1].train_rows
    train = data.iloc[train_rows]
    model = fit_live_model(train, features.loc[train.index], config)

    days = [t.date() for t in data["issue_time"].drop_duplicates().tail(live.replay_days)]
    replayed = replay(days, model, actuals, data_config, config, live)
    backtest = pd.read_parquet(data_config.paths.reports / "backtest" / "hours.parquet")
    both = replayed.merge(backtest, on=["issue_time", "valid_time"], suffixes=("", "_backtest"))

    print(f"{len(days)} days, {len(replayed)} hours replayed, {len(both)} compared")
    for name in ("p10", "p50", "p90"):
        gap = (both[name] - both[f"{name}_backtest"]).abs()
        exact = (gap < 1).mean()
        print(
            f"{name}: average difference {gap.mean():.1f} MW, largest {gap.max():.0f} MW, ", end=""
        )
        print(f"{exact:.0%} of hours within 1 MW")
    same = (both["stress_warning"] == both["warned_ours"]).mean()
    print(f"same stress warning in {same:.1%} of hours")
    for name, column in {"replay": "p50", "backtest": "p50_backtest"}.items():
        print(f"P50 error, {name}: {(both[column] - both['net_load_mw']).abs().mean():,.0f} MW")
    both.to_parquet(data_config.paths.reports / "live_replay.parquet", index=False)


if __name__ == "__main__":
    main()

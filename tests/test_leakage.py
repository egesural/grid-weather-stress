"""Leakage rules: every value in a dataset row must have been knowable at its issue time."""

from datetime import date

import numpy as np
import pandas as pd
import pytest

from grid_stress.config import load_data_config, load_model_config
from grid_stress.data.build_dataset import (
    actual_net_load,
    build_dataset,
    forecast_rows,
    newest_forecast,
    to_hour_end,
)
from grid_stress.features import build_features, last_known_hour

UTC = "UTC"
CONFIG = load_data_config()
MODEL_CONFIG = load_model_config()
TARGET = MODEL_CONFIG.target


def rows_for(day: date) -> pd.DataFrame:
    return forecast_rows([day], CONFIG, TARGET)


def test_target_hour_is_issue_time_plus_horizon():
    rows = rows_for(date(2024, 1, 15))
    assert (rows["valid_time"] - rows["issue_time"] == rows["horizon_h"] * pd.Timedelta("1h")).all()
    assert rows["horizon_h"].tolist() == TARGET.horizons_h


def test_hrrr_run_was_published_before_issue_time():
    rows = rows_for(date(2024, 7, 15))
    lag = pd.Timedelta(hours=CONFIG.hrrr.availability_lag_h)
    assert (rows["cycle_time"] + lag <= rows["issue_time"]).all()


def test_ercot_hour_start_labels_become_hour_end():
    report = pd.DataFrame({"interval_start": [pd.Timestamp("2024-01-15 06:00", tz=UTC)]})
    assert to_hour_end(report)["time"].iloc[0] == pd.Timestamp("2024-01-15 07:00", tz=UTC)


def test_benchmark_ignores_publications_after_issue_time():
    rows = rows_for(date(2024, 1, 15)).head(1)
    issue, valid = rows["issue_time"].iloc[0], rows["valid_time"].iloc[0]
    report = pd.DataFrame(
        {
            "publish_time": [issue - pd.Timedelta("30min"), issue + pd.Timedelta("30min")],
            "time": [valid, valid],
            "forecast_mw": [100.0, 999.0],  # 999 was published too late
        }
    )
    assert newest_forecast(report, rows).tolist() == [100.0]


def test_weather_from_a_later_hrrr_run_is_never_joined():
    rows = rows_for(date(2024, 1, 15)).head(1)
    allowed, valid = rows["cycle_time"].iloc[0], rows["valid_time"].iloc[0]
    later_run = allowed + pd.Timedelta(hours=6)  # fresher, but not published at issue time
    hrrr = pd.DataFrame(
        {
            "cycle_time": [allowed, later_run],
            "lead_h": [0, 0],
            "valid_time": [valid, valid],
            "point": ["houston", "houston"],
            "t2m": [280.0, 999.0],
        }
    )
    empty_report = pd.DataFrame(
        {
            "publish_time": pd.Series(dtype="datetime64[ns, UTC]"),
            "time": pd.Series(dtype="datetime64[ns, UTC]"),
            "forecast_mw": pd.Series(dtype="float32"),
        }
    )
    reports = {"load_forecast": empty_report, "wind": empty_report, "solar": empty_report}
    actuals = pd.DataFrame({"net_load_mw": [50_000.0]}, index=[valid])

    data = build_dataset(actuals, reports, hrrr, rows)
    assert data["t2m_houston"].tolist() == [280.0]


def test_actual_wind_uses_the_latest_measured_value():
    time = pd.Timestamp("2024-01-15 07:00", tz=UTC)
    wind = pd.DataFrame(
        {
            "time": [time, time, time],
            "publish_time": pd.to_datetime(
                ["2024-01-15 07:55", "2024-01-15 08:55", "2024-01-15 09:55"], utc=True
            ),
            "gen_mw": [10_000.0, 10_500.0, float("nan")],  # last publication: not measured
        }
    )
    solar = wind.assign(gen_mw=[0.0, 0.0, 0.0])
    load = pd.DataFrame({"time": [time], "load_mw": [50_000.0]})
    actuals = actual_net_load(load, wind, solar)
    assert actuals.loc[time, "net_load_mw"] == 39_500.0


def make_history(last_day: str, days: int = 45) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Random weather and actuals for `days` issue days ending on `last_day`."""
    rng = np.random.default_rng(0)
    issue_days = pd.date_range(end=last_day, periods=days, freq="D").date
    data = forecast_rows(issue_days, CONFIG, TARGET)
    for point in CONFIG.weather_points:
        for variable in ("t2m", "d2m", "u80", "v80", "dswrf", "tcc"):
            data[f"{variable}_{point.name}"] = rng.uniform(1, 300, len(data))
    hours = pd.date_range(
        data["issue_time"].min() - pd.Timedelta("9D"), data["valid_time"].max(), freq="h"
    )
    columns = ["load_mw", "wind_mw", "solar_mw", "net_load_mw"]
    actuals = pd.DataFrame(rng.uniform(1, 9, (len(hours), 4)), index=hours, columns=columns)
    return data, actuals


# A normal day, the day clocks go forward, the day they go back, and the day after.
@pytest.mark.parametrize("day", ["2024-07-15", "2024-03-10", "2024-11-03", "2024-11-04"])
def test_features_do_not_change_when_unpublished_values_change(day):
    data, actuals = make_history(day)
    today = data["issue_time"] == data["issue_time"].max()
    before = build_features(data, actuals, CONFIG, MODEL_CONFIG)[today]

    midnight = pd.Timestamp(day, tz=CONFIG.ercot.timezone)  # load is known only up to here
    actuals.loc[actuals.index > midnight] = 1e6
    after = build_features(data, actuals, CONFIG, MODEL_CONFIG)[today]
    pd.testing.assert_frame_equal(before, after)


def test_yesterdays_last_hour_is_used():
    """The rule must not be too strict either: midnight itself is published."""
    data, actuals = make_history("2024-07-15")
    midnight = pd.Timestamp("2024-07-15", tz=CONFIG.ercot.timezone).tz_convert(UTC)
    features = build_features(data, actuals, CONFIG, MODEL_CONFIG)
    assert features["net_load_lag_48h"].iloc[-1] == pytest.approx(
        actuals.loc[midnight, "net_load_mw"]
    )


def test_load_is_a_day_older_before_ercots_daily_file_is_out():
    issue = pd.Series(pd.to_datetime(["2024-07-15 05:00", "2024-07-15 10:00"]))
    known = last_known_hour(issue.dt.tz_localize(CONFIG.ercot.timezone), CONFIG.ercot.timezone, 6)
    local = known.dt.tz_convert(CONFIG.ercot.timezone).dt.tz_localize(None)
    assert local.tolist() == [pd.Timestamp("2024-07-14"), pd.Timestamp("2024-07-15")]


def test_ercot_forecast_and_target_are_not_features():
    data, actuals = make_history("2024-07-15")
    data["net_load_mw"], data["ercot_net_load_mw"] = 1.0, 2.0
    columns = build_features(data, actuals, CONFIG, MODEL_CONFIG).columns
    assert not {"net_load_mw", "ercot_net_load_mw"} & set(columns)

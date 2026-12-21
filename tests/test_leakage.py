"""Leakage rules: every value in a dataset row must have been knowable at its issue time."""

from datetime import date

import pandas as pd

from grid_stress.config import load_data_config, load_model_config
from grid_stress.data.build_dataset import (
    actual_net_load,
    build_dataset,
    forecast_rows,
    newest_forecast,
    to_hour_end,
)

UTC = "UTC"
CONFIG = load_data_config()
TARGET = load_model_config().target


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

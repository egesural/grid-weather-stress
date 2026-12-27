"""The live job uses only what was published by issue time, and never fakes a late forecast."""

from datetime import date

import joblib
import numpy as np
import pandas as pd
import pytest

from grid_stress.config import load_data_config, load_live_config
from grid_stress.live import reasons
from grid_stress.live.forecast import check_complete, check_time, update_peaks
from grid_stress.live.inputs import (
    add_older_peaks,
    daily_peaks,
    recent_actuals,
    report_windows,
    weather_days,
)
from grid_stress.live.model import LiveModel, read_model, save_model

CONFIG = load_data_config()
INPUTS = load_live_config().inputs
CENTRAL = "US/Central"
ISSUE_TIME = pd.Timestamp("2026-12-10 10:00", tz=CENTRAL).tz_convert("UTC")
LAST_MIDNIGHT = pd.Timestamp("2026-12-10", tz=CENTRAL).tz_convert("UTC")


def hourly(value: float, hours: int = 48) -> pd.DataFrame:
    """The same wind and solar output in every hour up to last midnight."""
    index = pd.date_range(end=LAST_MIDNIGHT, periods=hours, freq="h")
    return pd.DataFrame({"wind_mw": value, "solar_mw": value}, index=index)


def report(published: pd.Timestamp, gen_mw: float) -> pd.DataFrame:
    starts = pd.date_range(end=LAST_MIDNIGHT + pd.Timedelta(hours=5), periods=30, freq="h")
    return pd.DataFrame(
        {
            "interval_start": starts,
            "publish_time": published,
            "gen_mw": gen_mw,
            "forecast_mw": gen_mw,
        }
    )


def test_reports_published_after_issue_time_are_ignored():
    minute = pd.Timedelta(minutes=1)
    reports = [report(ISSUE_TIME - minute, 100.0), report(ISSUE_TIME + minute, 999.0)]
    renewable = pd.concat(reports)
    load = report(ISSUE_TIME, 500.0).rename(columns={"gen_mw": "load_mw"})
    actuals = recent_actuals(
        {"load": load, "wind": renewable, "solar": renewable}, ISSUE_TIME, CONFIG
    )
    assert (actuals["wind_mw"] == 100).all()
    assert actuals.index.max() == LAST_MIDNIGHT  # nothing from the issue day itself


def test_report_windows_end_at_issue_time_on_each_day():
    windows = report_windows(ISSUE_TIME, CENTRAL, INPUTS)
    assert len(windows) == INPUTS.history_days
    assert windows[0][1] == ISSUE_TIME
    assert all(end.hour == 10 for _, end in windows)


def test_older_peaks_count_towards_the_fleet_size():
    peaks = pd.DataFrame(
        {"wind_mw": [900.0, 5000.0], "solar_mw": [800.0, 5000.0]},
        index=[date(2026, 11, 20), date(2026, 10, 1)],
    )
    extended = add_older_peaks(hourly(100.0), peaks, 720, CENTRAL)
    assert len(extended) == 720
    # 20 November is inside the last 30 days; 1 October is too old to count.
    assert extended["wind_mw"].max() == 900
    assert extended["solar_mw"].max() == 800


def test_daily_peaks_skip_days_without_all_hours():
    assert list(daily_peaks(hourly(100.0, hours=30), CENTRAL).index) == [date(2026, 12, 9)]


def test_new_peaks_replace_old_ones_and_keep_the_rest():
    old = pd.DataFrame(
        {"wind_mw": [1.0, 2.0], "solar_mw": [1.0, 2.0]},
        index=[date(2026, 12, 1), date(2026, 12, 9)],
    )
    peaks = update_peaks(hourly(100.0), old, CENTRAL)
    assert peaks["wind_mw"].tolist() == [1, 100, 100]


def test_weather_covers_every_known_day():
    days = weather_days(date(2026, 12, 10), INPUTS)
    # The forecast issued on 2 December covers 3 December, seven days back.
    assert days[0] == date(2026, 12, 2)
    assert days[-1] == date(2026, 12, 10)


@pytest.mark.parametrize("now", ["2026-12-10 09:59", "2026-12-11 00:00"])
def test_no_forecast_too_early_or_after_the_day_has_begun(now):
    with pytest.raises(SystemExit):
        check_time(pd.Timestamp(now, tz=CENTRAL), ISSUE_TIME, CENTRAL)


def test_a_late_start_on_the_issue_day_is_fine():
    check_time(pd.Timestamp("2026-12-10 23:59", tz=CENTRAL), ISSUE_TIME, CENTRAL)


def test_missing_inputs_stop_the_forecast():
    names = ["temp_cities", "expected_wind", "expected_solar", "net_load_recent", "load_last_week"]
    features = pd.DataFrame(1.0, index=[0, 1], columns=names)
    check_complete(features)
    features.loc[1, "expected_wind"] = np.nan
    with pytest.raises(RuntimeError, match="expected_wind"):
        check_complete(features)


def test_saved_model_opens_without_the_script_that_made_it(tmp_path):
    model = LiveModel(None, {0.5: 10.0}, 55_000.0, ["hour"], date(2026, 11, 30))
    save_model(model, tmp_path / "model.joblib")
    assert type(joblib.load(tmp_path / "model.joblib")) is dict
    assert read_model(tmp_path / "model.joblib") == model


def test_reasons_add_up_to_the_highest_hour(monkeypatch):
    rows = pd.DataFrame({"p50": [30_000.0, 40_000.0], "valid_time": [ISSUE_TIME, LAST_MIDNIGHT]})
    table = pd.DataFrame({"mw": [6000.0, -1000.0], "reason": ["Cold", "Windy"]})
    asked = []

    def fake_drivers(models, row, typical, config):
        asked.append(row.index.tolist())
        return table

    monkeypatch.setattr(reasons, "build_features", lambda *_: pd.DataFrame({"hour": [1, 2]}))
    monkeypatch.setattr(reasons, "drivers", fake_drivers)
    model = LiveModel(None, {}, 55_000.0, ["hour"], date(2026, 11, 30))
    result = reasons.peak_reasons(rows, None, None, model, None, CONFIG, None)
    assert asked == [[1]]  # only the highest hour is explained
    assert result["average_mw"] + sum(r["mw"] for r in result["reasons"]) == 40_000

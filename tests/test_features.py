"""Features mean what their names say (leakage is covered in test_leakage.py)."""

import pandas as pd

from grid_stress.features import calendar_features, recent_same_hour


def test_recent_same_hour_skips_missing_and_unpublished_days():
    hours = pd.date_range("2024-07-01", periods=24 * 10, freq="h", tz="UTC")
    series = pd.Series(100.0, index=hours)
    target = pd.Series([pd.Timestamp("2024-07-08 12:00", tz="UTC")])
    series[target[0] - pd.Timedelta("48h")] = 40.0
    series[target[0] - pd.Timedelta("72h")] = float("nan")  # missing
    series[target[0] - pd.Timedelta("24h")] = 9_999.0  # after `known`
    known = target - pd.Timedelta("36h")
    assert recent_same_hour(series, target, known, [24, 48, 72, 96]).tolist() == [70.0]


def test_calendar_uses_central_time_and_the_start_of_the_hour():
    # The hour ENDING at midnight after July 4 still belongs to July 4 (a Thursday).
    valid = pd.Series([pd.Timestamp("2024-07-05 00:00", tz="US/Central").tz_convert("UTC")])
    row = calendar_features(valid, "US/Central").iloc[0]
    assert (row["hour"], row["weekday"], row["is_holiday"]) == (23, 3, 1)

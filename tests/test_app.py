"""The app's data: whole numbers, in time order, that JSON can hold."""

import json

import pandas as pd

from grid_stress.report.build_app import SERIES, alert_levels, event_entry, level_numbers


def test_event_hours_are_sorted_and_ready_for_json():
    times = pd.to_datetime(["2026-07-22T02:00Z", "2026-07-22T01:00Z"])
    hours = pd.DataFrame({"valid_time": times, **dict.fromkeys(SERIES, [2000.4, 1000.4])})
    entry = json.loads(json.dumps(event_entry("Heat", "note", "facts", hours, [])))
    assert entry["hours"]["valid_time"] == ["2026-07-22T01:00:00Z", "2026-07-22T02:00:00Z"]
    assert entry["hours"]["p50"] == [1000, 2000]


def test_warning_needs_the_middle_forecast_and_watch_only_the_high_end():
    p50, p90 = pd.Series([60.0, 50.0, 40.0]), pd.Series([65.0, 58.0, 45.0])
    levels = alert_levels(p50, p90, pd.Series([55.0] * 3))
    assert levels.tolist() == ["warning", "watch", "none"]


def test_each_level_has_its_own_track_record():
    hours = pd.DataFrame(
        {
            "p50": [60.0, 60.0, 50.0, 50.0],
            "p90": [65.0, 65.0, 58.0, 58.0],
            "net_load_mw": [56.0, 57.0, 56.0, 50.0],
            "stress_threshold_mw": 55.0,
        }
    )
    assert level_numbers(hours) == {
        "warning_right": "100%",
        "warning_caught": "67%",
        "watch_right": "50%",
        "watch_caught": "33%",
    }

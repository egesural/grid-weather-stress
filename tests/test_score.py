"""Live score: only forecasts saved once and in time count, and the numbers are right."""

from datetime import date

import pandas as pd
import pytest

from grid_stress.config import load_backtest_config, load_data_config, load_live_config
from grid_stress.live.score import accuracy, last_complete_day, list_days, trading
from grid_stress.report.live_section import (
    day_sentence,
    live_section,
    newest_days,
    warning_sentence,
)

CONFIG = load_data_config()
CENTRAL = "US/Central"
FIRST_DAY = date(2026, 12, 26)


def central(text: str) -> pd.Timestamp:
    return pd.Timestamp(text, tz=CENTRAL)


def test_a_day_waits_until_the_next_day_is_over_and_its_load_is_posted():
    assert last_complete_day(central("2026-12-28 05:00"), CONFIG) == date(2026, 12, 25)
    assert last_complete_day(central("2026-12-28 07:00"), CONFIG) == date(2026, 12, 26)


def test_every_day_since_the_start_gets_a_status():
    saved = {
        date(2026, 12, 25): [central("2026-12-24 18:00")],  # a test, before the start
        date(2026, 12, 26): [central("2026-12-25 10:20")],
        date(2026, 12, 28): [central("2026-12-28 00:00")],
        date(2026, 12, 29): [central("2026-12-28 10:20"), central("2026-12-30 09:00")],
        date(2026, 12, 30): [central("2026-12-29 10:20")],
        date(2027, 1, 1): [central("2026-12-31 10:20")],  # has not begun yet
    }
    days = list_days(saved, central("2026-12-31 12:00"), FIRST_DAY, CONFIG)
    assert days.tolist() == [
        "scored",
        "missed",
        "saved too late",
        "changed after saving",
        "waiting for data",
        "missed",
    ]


def test_nothing_is_listed_before_the_first_day():
    assert list_days({}, central("2026-12-25 12:00"), FIRST_DAY, CONFIG).empty


def test_accuracy_counts_errors_band_and_warnings():
    hours = pd.DataFrame(
        {
            "net_load_mw": [50.0, 70.0, 40.0, 80.0],
            "p10": [45.0, 50.0, 45.0, 70.0],
            "p50": [50.0, 60.0, 50.0, 80.0],
            "p90": [55.0, 65.0, 62.0, 90.0],
            "ercot": [40.0, 70.0, 40.0, 60.0],
            "blend": [45.0, 65.0, 45.0, 70.0],
            "stress_threshold_mw": 60.0,
            "warned_ours": [False, True, True, True],
        }
    )
    scores = accuracy(hours)
    assert scores["mae_p50"] == 5
    assert scores["mae_stressed_ercot"] == 10
    assert scores["coverage"] == 0.5
    assert scores["recall"] == 1
    assert scores["precision"] == pytest.approx(2 / 3)


def day_of_hours(our_peak: float) -> pd.DataFrame:
    """Cheap nights, expensive evenings, and real-time prices twice as far apart."""
    expensive = [hour >= 18 for hour in range(24)]
    return pd.DataFrame(
        {
            "issue_time": central("2026-12-25 10:00"),
            "horizon_h": range(15, 39),
            "p50": [our_peak if high else 30.0 for high in expensive],
            "p90": 60.0,
            "blend": [50.0 if high else 30.0 for high in expensive],
            "ercot": [50.0 if high else 30.0 for high in expensive],
            "stress_threshold_mw": 70.0,
            "da_price": [50.0 if high else 10.0 for high in expensive],
            "rt_price": [100.0 if high else 20.0 for high in expensive],
            **dict.fromkeys(["value_ours", "value_disagreement", "value_always_more"], 1.0),
            "usual_revenue": 1.0,
        }
    )


def test_battery_leaves_the_usual_plan_only_when_our_peak_is_higher():
    settings, scoring = load_backtest_config(), load_live_config().scoring
    assert trading(day_of_hours(our_peak=49.0), settings, scoring)["battery"] == 0
    higher = trading(day_of_hours(our_peak=51.0), settings, scoring)
    # Real-time prices are double, so the same hours earn twice as much.
    assert higher["battery"] == pytest.approx(higher["battery_usual_revenue"])


def test_report_names_missed_days_and_warns_while_there_are_few():
    days = pd.Series(
        ["scored", "missed", "waiting for data"],
        index=pd.date_range("2026-12-26", periods=3),
    )
    text = day_sentence(days, load_live_config().scoring)
    assert "Days scored: 1" in text
    assert "too few to judge" in text
    assert "27 Dec 2026 (missed)" in text
    assert "28 Dec" not in text


def test_report_has_no_percentages_without_stressed_hours_or_warnings():
    text = warning_sentence({"stressed_hours": 0, "warned_hours": 0})
    assert text == "No hour was stressed. We gave no warnings."


def test_report_works_before_the_first_score(tmp_path):
    live = load_live_config()
    live = live.model_copy(update={"files": live.files.model_copy(update={"scores": tmp_path})})
    assert "No day is scored yet" in live_section(live, load_backtest_config(), CENTRAL)


def test_chart_leaves_a_gap_for_missing_hours():
    times = pd.to_datetime(["2026-12-26 01:00Z", "2026-12-26 02:00Z", "2026-12-26 05:00Z"])
    hours = pd.DataFrame({"valid_time": times, "issue_time": times[0], "p50": 1.0})
    assert newest_days(hours, 14)["p50"].isna().tolist() == [False, False, True, True, False]

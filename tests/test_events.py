"""Event detection: extreme days are flagged and nearby days merged into one event."""

from datetime import date

import pandas as pd

from grid_stress.backtest.events import find_events, matching_name
from grid_stress.config import Detection, Event


def make_daily() -> pd.DataFrame:
    """30 calm days with two spikes: days 10-11 (net load) and day 25 (price)."""
    days = pd.date_range("2024-01-01", periods=30, freq="D").date
    daily = pd.DataFrame({"net_load_mw": 40_000.0, "rt_price": 30.0}, index=days)
    daily.loc[days[10], "net_load_mw"] = 70_000.0
    daily.loc[days[11], "net_load_mw"] = 69_000.0
    daily.loc[days[25], "rt_price"] = 5_000.0
    return daily


def test_spikes_become_events_and_close_days_merge():
    found = find_events(make_daily(), Detection(percentile=90, min_days_apart=3))
    assert len(found) == 2
    assert found["start"].tolist() == [date(2024, 1, 11), date(2024, 1, 26)]
    assert found["end"].iloc[0] == date(2024, 1, 12)
    assert found["max_rt_price"].iloc[1] == 5_000.0


def test_named_event_matches_when_dates_overlap():
    named = [Event(name="Storm", start=date(2024, 1, 12), end=date(2024, 1, 14), note="")]
    assert matching_name(date(2024, 1, 11), date(2024, 1, 12), named) == "Storm"
    assert matching_name(date(2024, 1, 20), date(2024, 1, 21), named) == ""

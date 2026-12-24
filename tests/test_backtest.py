"""Backtest: event hours, the farm's revenue and the plain-English drivers."""

from datetime import date

import pandas as pd
import pytest

from grid_stress.backtest.disagreement import direction, rule_value, shuffled_values
from grid_stress.backtest.explain import group_of
from grid_stress.backtest.value import farm_hours, farm_scale
from grid_stress.backtest.walk_forward import drop_load_shed, event_rows
from grid_stress.config import Event, load_backtest_config
from grid_stress.report.build_report import count_of, dollars

FARM = load_backtest_config().farm
CENTRAL = "US/Central"


def one_hour(p90: float, ercot: float, net_load: float) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "issue_time": [pd.Timestamp("2024-08-19 15:00", tz="UTC")],
            "valid_time": [pd.Timestamp("2024-08-21 01:00", tz="UTC")],
            "net_load_mw": [net_load],
            "p90": [p90],
            "ercot": [ercot],
            "stress_threshold_mw": [60_000.0],
        }
    )


def value_of_one_hour(rows: pd.DataFrame, da_price: float, rt_price: float) -> pd.Series:
    # Wind is constant, so the farm always makes exactly capacity x capacity factor.
    times = pd.date_range("2023-08-01", "2024-08-22", freq="h", tz="UTC")
    wind = pd.Series(10_000.0, index=times)
    prices = pd.DataFrame({"da": da_price, "rt": rt_price}, index=times)
    return farm_hours(rows, pd.Series([10_000.0]), wind, prices, FARM).iloc[0]


def test_event_covers_whole_local_days():
    event = Event(name="x", start=date(2024, 8, 20), end=date(2024, 8, 20), note="")
    # Hour ending 00:00 local belongs to the day before, hour ending 24:00 to the day itself.
    local = pd.to_datetime(["2024-08-20 00:00", "2024-08-20 01:00", "2024-08-21 00:00"])
    times = pd.Series(local.tz_localize(CENTRAL).tz_convert("UTC"))
    assert event_rows(times, event, CENTRAL).tolist() == [False, True, True]


def test_only_load_shed_events_are_removed_from_training():
    times = pd.Series(pd.to_datetime(["2021-02-15 18:00", "2022-12-23 18:00"], utc=True))
    data = pd.DataFrame({"valid_time": times})
    day = {"note": "", "start": date(2021, 2, 15), "end": date(2021, 2, 15)}
    heavy = Event(name="blackout", load_shed=True, **day)
    normal = Event(name="cold", start=date(2022, 12, 23), end=date(2022, 12, 23), note="")
    assert drop_load_shed(data, [heavy, normal], CENTRAL).index.tolist() == [1]


def test_farm_averages_its_capacity_factor():
    times = pd.date_range("2023-01-01", "2024-02-01", freq="h", tz="UTC")
    wind = pd.Series(range(len(times)), index=times, dtype=float)
    issue = pd.Series([pd.Timestamp("2024-01-15 16:00", tz="UTC")])
    scale = farm_scale(wind, issue, FARM).iloc[0]
    past_year = wind.loc[: issue[0] - pd.Timedelta(days=1)].tail(FARM.history_h)
    assert (past_year * scale).mean() == pytest.approx(FARM.capacity_mw * FARM.capacity_factor)


def test_holding_back_earns_the_price_spread_when_real_time_spikes():
    hour = value_of_one_hour(one_hour(p90=65_000, ercot=50_000, net_load=62_000), 100, 1_100)
    held_back = FARM.capacity_mw * FARM.capacity_factor * FARM.hold_back_share
    assert hour["value_ours"] == pytest.approx(held_back * (1_100 - 100))
    assert hour["value_ercot"] == 0  # ERCOT's forecast gave no warning


def test_a_warning_costs_money_when_real_time_is_cheaper():
    hour = value_of_one_hour(one_hour(p90=65_000, ercot=65_000, net_load=62_000), 100, 40)
    assert hour["value_ours"] < 0


def test_revenue_without_a_warning_is_the_day_ahead_sale():
    hour = value_of_one_hour(one_hour(p90=50_000, ercot=50_000, net_load=50_000), 100, 1_100)
    assert hour["usual_revenue"] == pytest.approx(FARM.capacity_mw * FARM.capacity_factor * 100)
    assert hour["value_ours"] == 0


def test_every_feature_belongs_to_one_explanation_group():
    assert group_of("wind80_gulf_coast") == "wind"
    assert group_of("wind_recent") == "recent"
    assert group_of("expected_solar") == "sun"
    with pytest.raises(ValueError):
        group_of("moon_phase")


def test_report_numbers_are_readable():
    assert dollars(-421_428) == "−$421,000"
    assert dollars(82_893) == "+$83,000"
    assert dollars(120) == "$0"
    assert count_of(pd.Series([True, True])) == "all 2"
    assert count_of(pd.Series([True, False])) == "1 of the 2"


def disagreement_hours(gaps_mw: list[float]) -> pd.DataFrame:
    count = len(gaps_mw)
    return pd.DataFrame(
        {
            "issue_time": pd.date_range("2024-08-01 15:00", periods=count, freq="D", tz="UTC"),
            "horizon_h": 30,
            "ercot": 50_000.0,
            "p50": [50_000.0 + gap for gap in gaps_mw],
            "sold_mwh": 20.0,
            "da_price": 100.0,
            "rt_price": 300.0,
        }
    )


def test_rule_acts_only_on_clear_disagreement():
    hours = disagreement_hours([3_000, 1_000, -3_000])
    assert direction(hours, 2_000, both_ways=True).tolist() == [1, 0, -1]
    assert direction(hours, 2_000, both_ways=False).tolist() == [1, 0, 0]


def test_rule_earns_or_loses_the_spread_and_respects_farm_size():
    hours = disagreement_hours([0, 0])
    action = pd.Series([1, -1])
    # Real time is $200 dearer: selling 10 MWh less earns $2,000, selling 10 more loses it.
    assert rule_value(hours, action, 0.5, 50).tolist() == [2_000, -2_000]
    # A 25 MW farm can only add 5 MWh.
    assert rule_value(hours, action, 0.5, 25).tolist() == [2_000, -1_000]


def test_shuffling_days_keeps_the_number_of_actions():
    # Same prices every day, so moving the action to another day changes nothing.
    hours = disagreement_hours([3_000, 0, 0, 0])
    settings = load_backtest_config().holdout.model_copy(update={"resamples": 20})
    totals = shuffled_values(hours, direction(hours, 2_000, True), 0.5, 50, settings)
    assert set(totals.tolist()) == {2_000.0}

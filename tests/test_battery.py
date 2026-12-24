"""Battery: charging before discharging, revenue after losses, and which days are chosen."""

import numpy as np
import pandas as pd
import pytest

from grid_stress.backtest.battery import chosen_days, daily_revenue, schedule
from grid_stress.config import load_backtest_config

BATTERY = load_backtest_config().battery


def test_charges_in_the_lowest_and_discharges_in_the_highest_hours():
    day = pd.DataFrame([[30, 10, 12, 40, 90, 80]])
    assert schedule(day, 2).tolist() == [[0, -1, -1, 0, 1, 1]]


def test_never_discharges_before_charging():
    # The best prices come first, but the battery starts the day empty.
    day = pd.DataFrame([[100, 90, 10, 20, 30, 40]])
    assert schedule(day, 2).tolist() == [[0, 0, -1, -1, 1, 1]]


def test_every_day_has_one_full_cycle():
    signal = pd.DataFrame(np.random.default_rng(0).normal(size=(50, 24)))
    plan = schedule(signal, 2)
    assert ((plan == -1).sum(axis=1) == 2).all()
    assert ((plan == 1).sum(axis=1) == 2).all()
    last_charge = 23 - np.argmax(plan[:, ::-1] == -1, axis=1)
    assert (last_charge < np.argmax(plan == 1, axis=1)).all()


def test_revenue_pays_for_charging_and_loses_energy():
    prices = pd.DataFrame([[10.0, 10.0, 100.0, 100.0]])
    revenue = daily_revenue(np.array([[-1, -1, 1, 1]]), prices, BATTERY).iloc[0]
    charged = 2 * BATTERY.power_mw
    assert revenue == pytest.approx(charged * BATTERY.efficiency * 100 - charged * 10)


def test_chosen_days_follow_the_warning_and_the_peak():
    tables = {
        "p50": pd.DataFrame([[50, 60], [50, 52]]),
        "p90": pd.DataFrame([[55, 65], [55, 57]]),
        "ercot": pd.DataFrame([[50, 62], [50, 51]]),
        "stress_threshold_mw": pd.DataFrame([[60, 60], [60, 60]]),
    }
    assert chosen_days(tables, "stress warning").tolist() == [True, False]
    assert chosen_days(tables, "our peak above ERCOT").tolist() == [False, True]
    assert chosen_days(tables, "every day").all()

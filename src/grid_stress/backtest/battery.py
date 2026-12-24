"""What the net load forecast is worth to a 50 MW, 2-hour battery.

Backtest step 5. A battery earns by charging in cheap hours and discharging in expensive ones,
so knowing WHICH hours will be tight could be worth money.

- Usual plan: choose the hours by day-ahead price and trade at day-ahead prices.
- Our plan: on some days, choose the hours by forecast net load and trade at real-time prices.
- Rivals: other plans that do not use our forecast. Ours is only useful if it beats them.
The versions are compared on the early years and the best one is tested on the later ones.

Usage:
    uv run python -m grid_stress.backtest.battery
"""

from itertools import product

import numpy as np
import pandas as pd

from grid_stress.backtest.disagreement import weekly_range
from grid_stress.config import Battery, load_backtest_config, load_data_config

COLUMNS = ["p50", "p90", "blend", "ercot", "stress_threshold_mw", "da_price", "rt_price"]
USUAL = "usual: day-ahead"


def daily_tables(hours: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """One table per column: a row per operating day, a column per hour of that day."""
    wide = hours.pivot(index="issue_time", columns="horizon_h", values=COLUMNS).dropna()
    return {column: wide[column] for column in COLUMNS}


def schedule(signal: pd.DataFrame, duration_h: int) -> np.ndarray:
    """-1 in charging hours, +1 in discharging hours, 0 otherwise, for every day.

    Tries every moment of the day as the switch from charging to discharging: the lowest hours
    before it and the highest hours after it. Keeps the switch with the widest gap.
    """
    values = signal.to_numpy()
    n_days, n_hours = values.shape
    best_gap = np.full(n_days, -np.inf)
    best = np.zeros_like(values)
    for switch in range(duration_h, n_hours - duration_h + 1):
        lowest = np.argsort(values[:, :switch], axis=1)[:, :duration_h]
        highest = switch + np.argsort(-values[:, switch:], axis=1)[:, :duration_h]
        plan = np.zeros_like(values)
        np.put_along_axis(plan, lowest, -1, axis=1)
        np.put_along_axis(plan, highest, 1, axis=1)
        gap = (plan * values).sum(axis=1)
        better = gap > best_gap
        best[better], best_gap[better] = plan[better], gap[better]
    return best


def daily_revenue(plan: np.ndarray, prices: pd.DataFrame, battery: Battery) -> pd.Series:
    """USD per day: pay for every MWh charged, sell what is left after losses."""
    mwh = np.where(plan > 0, battery.efficiency, 1) * plan * battery.power_mw
    return (prices * mwh).sum(axis=1)


def chosen_days(tables: dict[str, pd.DataFrame], days: str) -> pd.Series:
    """Days on which our plan leaves the usual one."""
    if days == "every day":
        return pd.Series(True, index=tables["p50"].index)
    if days == "stress warning":
        return (tables["p90"] > tables["stress_threshold_mw"]).any(axis=1)
    return tables["p50"].max(axis=1) > tables["ercot"].max(axis=1)


def our_plans(tables: dict[str, pd.DataFrame], battery: Battery) -> pd.DataFrame:
    """Daily revenue of every version of our plan."""
    usual = daily_revenue(
        schedule(tables["da_price"], battery.duration_h), tables["da_price"], battery
    )
    plans = {}
    for source, days in product(battery.hours_from, battery.days):
        plan = schedule(tables[source], battery.duration_h)
        real_time = daily_revenue(plan, tables["rt_price"], battery)
        plans[f"{source}, {days}"] = real_time.where(chosen_days(tables, days), usual)
    return pd.DataFrame(plans)


def rival_plans(tables: dict[str, pd.DataFrame], battery: Battery) -> pd.DataFrame:
    """Daily revenue of plans that do not use our forecast."""
    by_price = schedule(tables["da_price"], battery.duration_h)
    by_ercot = schedule(tables["ercot"], battery.duration_h)
    usual = daily_revenue(by_price, tables["da_price"], battery)
    ercot_real_time = daily_revenue(by_ercot, tables["rt_price"], battery)
    ercot_warning = (tables["ercot"] > tables["stress_threshold_mw"]).any(axis=1)
    return pd.DataFrame(
        {
            USUAL: usual,
            "day-ahead hours, real-time prices": daily_revenue(
                by_price, tables["rt_price"], battery
            ),
            "ERCOT forecast, every day": ercot_real_time,
            "ERCOT forecast, stress warning": ercot_real_time.where(ercot_warning, usual),
        }
    )


def perfect_plan(tables: dict[str, pd.DataFrame], battery: Battery) -> pd.Series:
    """The most a daily cycle could earn in real time, with prices known in advance."""
    return daily_revenue(
        schedule(tables["rt_price"], battery.duration_h), tables["rt_price"], battery
    )


def hours_before_auction(tables: dict[str, pd.DataFrame], battery: Battery) -> pd.DataFrame:
    """Daily revenue at day-ahead prices when the hours must be chosen before the auction.

    Added after the first result: bids are due at 10:00, when tomorrow's prices are unknown,
    so the usual plan looks better than it could be in practice. Nothing is chosen or claimed
    from this table.
    """
    signals = {
        "blend": tables["blend"],
        "ercot": tables["ercot"],
        "yesterday": tables["da_price"].shift(1).bfill(),
    }
    return pd.DataFrame(
        {
            name: daily_revenue(schedule(signal, battery.duration_h), tables["da_price"], battery)
            for name, signal in signals.items()
        }
    )


def main() -> None:
    config, settings = load_data_config(), load_backtest_config()
    battery, holdout = settings.battery, settings.holdout
    folder = config.paths.reports / "backtest"
    tables = daily_tables(pd.read_parquet(folder / "hours.parquet"))
    ours, rivals = our_plans(tables, battery), rival_plans(tables, battery)
    revenue = ours.join(rivals).assign(perfect=perfect_plan(tables, battery))

    # A forecast issued on one day is for the next day's operation.
    operating_day = revenue.index.tz_convert(config.ercot.timezone).date + pd.Timedelta(days=1)
    is_late = pd.Series(operating_day >= holdout.test_start, index=revenue.index)
    early, late = revenue[~is_late], revenue[is_late]
    best, rival = early[ours.columns].sum().idxmax(), early[rivals.columns].sum().idxmax()

    totals = pd.DataFrame({"chosen_on": early.sum(), "tested_on": late.sum()})
    totals["is_ours"] = totals.index.isin(ours.columns)
    totals["is_best"] = totals.index.isin([best, rival])
    weeks = pd.Series(late.index.tz_localize(None).to_period("W"), index=late.index)
    result = {"days_early": len(early), "days_late": len(late)}
    before_auction = hours_before_auction(tables, battery)[is_late].sum()
    result |= {f"auction_{name}": total for name, total in before_auction.items()}
    for name, other in (("usual", USUAL), ("rival", rival)):
        extra = late[best] - late[other]
        low, high = weekly_range(extra, weeks, holdout)
        result |= {f"over_{name}": extra.sum(), f"{name}_low": low, f"{name}_high": high}

    revenue.to_parquet(folder / "battery_days.parquet")
    totals.rename_axis("plan").reset_index().to_parquet(folder / "battery_plans.parquet")
    pd.DataFrame([result]).to_parquet(folder / "battery_result.parquet")
    print(totals.round(0).to_string())
    print(f"chosen: {best} | best rival: {rival}")
    print(pd.Series(result).round(0).to_string())


if __name__ == "__main__":
    main()

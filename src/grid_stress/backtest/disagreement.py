"""Second selling rule: act only when our forecast clearly disagrees with ERCOT's.

Backtest step 4. Everyone sees ERCOT's forecast, so day-ahead prices include it. If ours is
much higher, real-time prices may end up above day-ahead: sell less day-ahead. If ours is much
lower, sell more. The version is chosen on the early years and tested once on the later ones.

Usage:
    uv run python -m grid_stress.backtest.disagreement
"""

from itertools import product

import numpy as np
import pandas as pd

from grid_stress.config import (
    BacktestConfig,
    Disagreement,
    Holdout,
    load_backtest_config,
    load_data_config,
)


def direction(hours: pd.DataFrame, threshold_mw: float, both_ways: bool) -> pd.Series:
    """+1 = sell less day-ahead, -1 = sell more, 0 = usual plan."""
    gap = hours["p50"] - hours["ercot"]
    sell_less = (gap > threshold_mw).astype(int)
    sell_more = (gap < -threshold_mw).astype(int) if both_ways else 0
    return sell_less - sell_more


def rule_value(
    hours: pd.DataFrame, action: pd.Series | np.ndarray, share: float, capacity_mw: float
) -> pd.Series:
    """Extra revenue per hour (USD) compared with selling the whole forecast day-ahead."""
    planned = hours["sold_mwh"] * (1 - share * action)
    change = planned.clip(upper=capacity_mw) - hours["sold_mwh"]  # never above farm size
    return change * (hours["da_price"] - hours["rt_price"])


def compare_versions(
    hours: pd.DataFrame, settings: Disagreement, capacity_mw: float
) -> pd.DataFrame:
    """Total value of every version of the rule, best first."""
    rows = []
    for threshold, both_ways in product(settings.thresholds_mw, settings.both_ways):
        action = direction(hours, threshold, both_ways)
        value = rule_value(hours, action, settings.change_share, capacity_mw)
        rows.append(
            {
                "threshold_mw": threshold,
                "both_ways": both_ways,
                "hours_acted": int((action != 0).sum()),
                "value": value.sum(),
            }
        )
    return pd.DataFrame(rows).sort_values("value", ascending=False, ignore_index=True)


def weekly_range(value: pd.Series, weeks: pd.Series, settings: Holdout) -> tuple[float, float]:
    """90% range of the total when whole weeks are drawn again at random.

    Weeks and not hours, because prices during one heat wave move together.
    """
    totals = value.groupby(weeks).sum().to_numpy()
    rng = np.random.default_rng(settings.random_state)
    draws = rng.choice(totals, size=(settings.resamples, len(totals))).sum(axis=1)
    return float(np.percentile(draws, 5)), float(np.percentile(draws, 95))


def shuffled_values(
    hours: pd.DataFrame, action: pd.Series, share: float, capacity_mw: float, settings: Holdout
) -> np.ndarray:
    """Totals when each day's actions are moved to a random other day.

    This keeps how often, at which hours and in which direction the rule acts, and removes only
    the forecast's knowledge of WHICH days. A useful forecast must beat these.
    """
    days = action.groupby([hours["issue_time"], hours["horizon_h"]]).first().unstack().fillna(0)
    row = days.index.get_indexer(hours["issue_time"])
    column = days.columns.get_indexer(hours["horizon_h"])
    rng = np.random.default_rng(settings.random_state)
    totals = []
    for _ in range(settings.resamples):
        moved = days.to_numpy()[rng.permutation(len(days))][row, column]
        totals.append(rule_value(hours, moved, share, capacity_mw).sum())
    return np.array(totals)


def evaluate(hours: pd.DataFrame, version: pd.Series, settings: BacktestConfig) -> dict:
    """Value of one version, its 90% range and how often random days do as well."""
    share, capacity_mw = settings.disagreement.change_share, settings.farm.capacity_mw
    action = direction(hours, version["threshold_mw"], version["both_ways"])
    value = rule_value(hours, action, share, capacity_mw)
    weeks = hours["valid_time"].dt.tz_localize(None).dt.to_period("W")
    low, high = weekly_range(value, weeks, settings.holdout)
    # Needs no forecast. Added after the first test run, to see whether the gain is only the
    # usual gap between day-ahead and real-time prices. It played no part in the choice.
    every_hour = pd.Series(-1, index=hours.index)
    always_more = rule_value(hours, every_hour, share, capacity_mw)
    shuffled = shuffled_values(hours, action, share, capacity_mw, settings.holdout)
    return {
        "threshold_mw": version["threshold_mw"],
        "both_ways": version["both_ways"],
        "days": hours["issue_time"].nunique(),
        "hours_less": int((action > 0).sum()),
        "hours_more": int((action < 0).sum()),
        "value": value.sum(),
        "low": low,
        "high": high,
        "value_less": value[action > 0].sum(),
        "value_more": value[action < 0].sum(),
        "best_two_days": value.groupby(hours["issue_time"]).sum().nlargest(2).sum(),
        "always_more": always_more.sum(),
        "shuffled_mean": shuffled.mean(),
        "luck_share": (shuffled >= value.sum()).mean(),
    }


def main() -> None:
    config, settings = load_data_config(), load_backtest_config()
    folder = config.paths.reports / "backtest"
    hours = pd.read_parquet(folder / "hours.parquet")
    day = (hours["valid_time"] - pd.Timedelta(hours=1)).dt.tz_convert(config.ercot.timezone).dt.date
    is_late = day >= settings.holdout.test_start
    early, late = hours[~is_late], hours[is_late]

    versions = compare_versions(early, settings.disagreement, settings.farm.capacity_mw)
    print(versions.round(0).to_string())
    results = pd.DataFrame(
        {
            name: evaluate(rows, versions.iloc[0], settings)
            for name, rows in (("chosen_on", early), ("tested_on", late))
        }
    ).T
    versions.to_parquet(folder / "disagreement_versions.parquet")
    results.astype(float).to_parquet(folder / "disagreement_result.parquet")
    print(results.T.to_string())


if __name__ == "__main__":
    main()

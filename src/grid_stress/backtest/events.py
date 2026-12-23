"""Find extreme grid days in the data and compare them with the named events list.

Backtest step. A day is "extreme" when its peak net load or its highest real-time price
is above a high percentile of the whole period (configs/events.yaml, detection). Extreme
days close together are merged into one event. This only chooses which periods the
report looks at; it is never a model input, so using the whole period here is not leakage.

Usage:
    uv run python -m grid_stress.backtest.events
"""

from datetime import date

import pandas as pd

from grid_stress.config import DataConfig, Detection, Event, load_data_config, load_events_config


def hourly_prices(config: DataConfig, market: str) -> pd.Series:
    """Hub price ($/MWh) by hour end; market is "dam" (day-ahead) or "rtm" (real-time)."""
    paths = sorted((config.paths.raw_ercot / "prices").glob(f"{market}_*.parquet"))
    prices = pd.concat(pd.read_parquet(path) for path in paths)
    return prices.set_index(prices["interval_start"] + pd.Timedelta(hours=1))["price"]


def daily_extremes(actuals: pd.DataFrame, rt_prices: pd.Series, timezone: str) -> pd.DataFrame:
    """Peak net load (MW) and highest RT price ($/MWh) per local calendar day."""
    hourly = pd.DataFrame({"net_load_mw": actuals["net_load_mw"], "rt_price": rt_prices})
    local_day = hourly.index.tz_convert(timezone).date
    return hourly.groupby(local_day).max()


def find_events(daily: pd.DataFrame, detection: Detection) -> pd.DataFrame:
    """Group extreme days (above the percentile in either column) into events.

    The percentile is taken within each calendar year: ERCOT load grows every year, so one
    threshold over all years would flag only the newest summers.
    """
    year = pd.to_datetime(pd.Series(daily.index, index=daily.index)).dt.year
    limits = daily.groupby(year).transform("quantile", detection.percentile / 100)
    extreme = daily[(daily > limits).any(axis=1)].copy()
    days = pd.to_datetime(pd.Series(extreme.index, index=extreme.index))
    new_event = days.diff() > pd.Timedelta(days=detection.min_days_apart)
    extreme["event_id"] = new_event.cumsum().values
    return (
        extreme.reset_index(names="day")
        .groupby("event_id")
        .agg(
            start=("day", "min"),
            end=("day", "max"),
            peak_net_load_mw=("net_load_mw", "max"),
            max_rt_price=("rt_price", "max"),
        )
    )


def matching_name(start: date, end: date, named: list[Event]) -> str:
    """Name of the first named event overlapping [start, end], or '' if none."""
    for event in named:
        if event.start <= end and start <= event.end:
            return event.name
    return ""


def main() -> None:
    config = load_data_config()
    events_config = load_events_config()
    actuals = pd.read_parquet(config.paths.processed / "actuals.parquet")
    daily = daily_extremes(actuals, hourly_prices(config, "rtm"), config.ercot.timezone)
    found = find_events(daily, events_config.detection)
    found["named_event"] = [
        matching_name(row.start, row.end, events_config.events) for row in found.itertuples()
    ]
    pd.set_option("display.width", 160)
    print(found.round(0).to_string(index=False))

    found_names = set(found["named_event"])
    for event in events_config.events:
        if event.name not in found_names:
            print(f"named event not among the extremes: {event.name} ({event.start})")


if __name__ == "__main__":
    main()

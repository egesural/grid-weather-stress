"""Run the whole event backtest and save its tables for the report.

Backtest entry point: replay history, value the warnings, summarise and explain each event.
Output: Parquet/CSV files in data/reports/backtest/, read by report/build_report.py.

Usage:
    uv run python -m grid_stress.backtest.run
"""

import pandas as pd

from grid_stress.backtest.events import daily_extremes, find_events, hourly_prices, matching_name
from grid_stress.backtest.explain import drivers
from grid_stress.backtest.value import farm_hours
from grid_stress.backtest.walk_forward import (
    drop_load_shed,
    event_rows,
    forecast_early_event,
    walk_forward,
)
from grid_stress.config import (
    Event,
    EventsConfig,
    load_backtest_config,
    load_data_config,
    load_events_config,
    load_model_config,
)
from grid_stress.models.train import load_inputs


def all_events(daily: pd.DataFrame, config: EventsConfig) -> list[Event]:
    """The named events plus every other extreme period the detection rule finds."""
    found = find_events(daily, config.detection)
    extra = [
        Event(name=f"{row.start:%d %b %Y}", start=row.start, end=row.end, note="found by rule")
        for row in found.itertuples()
        if not matching_name(row.start, row.end, config.events)
    ]
    return sorted(config.events + extra, key=lambda event: event.start)


def summarise_event(event: Event, hours: pd.DataFrame) -> dict:
    """How the forecasts did at the event's highest net load hour, and over its hours."""
    peak = hours.loc[hours["net_load_mw"].idxmax()]
    threshold = peak["stress_threshold_mw"]
    stressed = hours["net_load_mw"] > threshold
    return {
        "event": event.name,
        "start": event.start,
        "end": event.end,
        "named": event.note != "found by rule",
        "peak_time": peak["valid_time"],
        "lead_h": peak["horizon_h"],
        **{f"peak_{name}": peak[name] for name in ("net_load_mw", "p10", "p50", "p90", "ercot")},
        "threshold": threshold,
        "peak_stressed": peak["net_load_mw"] > threshold,
        "peak_warned": peak["p90"] > threshold,
        "peak_warned_ercot": peak["ercot"] > threshold,
        "stressed_hours": int(stressed.sum()),
        "warned_stressed_hours": int((stressed & (hours["p90"] > threshold)).sum()),
        "max_rt_price": hours["rt_price"].max(),
        "value_ours": hours["value_ours"].sum(),
        "value_ercot": hours["value_ercot"].sum(),
        "usual_revenue": hours["usual_revenue"].sum(),
    }


def main() -> None:
    data_config, model_config = load_data_config(), load_model_config()
    events_config, settings = load_events_config(), load_backtest_config()
    timezone = data_config.ercot.timezone
    data, features, actuals = load_inputs(data_config, model_config)
    prices = pd.DataFrame(
        {"da": hourly_prices(data_config, "dam"), "rt": hourly_prices(data_config, "rtm")}
    )

    kept = drop_load_shed(data, events_config.events, timezone)
    predictions, models = walk_forward(
        kept, features.loc[kept.index], model_config, settings.walk_forward
    )
    early = pd.concat(
        forecast_early_event(data, features, event, model_config, timezone)
        for event in events_config.events
        if event.load_shed
    )

    def with_value(rows: pd.DataFrame) -> pd.DataFrame:
        wind_forecast = data.loc[rows.index, "ercot_wind_mw"]
        farm = farm_hours(rows, wind_forecast, actuals["wind_mw"], prices, settings.farm)
        return rows.join(farm.drop(columns="valid_time"))

    hours, early_hours = with_value(predictions), with_value(early)
    daily = daily_extremes(actuals, prices["rt"], timezone)
    summaries, reasons = [], []
    for event in all_events(daily, events_config):
        during = hours[event_rows(hours["valid_time"], event, timezone)]
        if during.empty:
            continue  # before the first replayed day (early 2021 and early 2022)
        summaries.append(summarise_event(event, during))
        peak = during["net_load_mw"].idxmax()
        # The average hour before the event, like the training data SHAP compares with.
        typical = features[data["valid_time"] < during["issue_time"].min()].mean()
        table = drivers(
            models[during.loc[peak, "fold"]], features.loc[[peak]], typical, model_config
        )
        reasons.append(table.assign(event=event.name))

    folder = data_config.paths.reports / "backtest"
    folder.mkdir(parents=True, exist_ok=True)
    hours.to_parquet(folder / "hours.parquet")
    early_hours.to_parquet(folder / "early_hours.parquet")
    pd.DataFrame(summaries).to_parquet(folder / "events.parquet")
    pd.concat(reasons).rename_axis("group").reset_index().to_parquet(folder / "drivers.parquet")
    print(f"backtest: {len(hours):,} hours, {len(summaries)} events, saved in {folder}")


if __name__ == "__main__":
    main()

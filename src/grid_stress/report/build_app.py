"""Write app/data.json: the past events and results shown by the web app in app/.

The app is a plain web page. It reads the daily forecasts straight from the branch `live` on
GitHub, so only the results of the backtest and of the live test must be prepared here.

The app has two alert levels: "warning" when our P50 passes the stress level (stress is likely) and
"watch" when only our P90 does (stress is possible). The report and the live test count both
as a warning, as their rules say.

Usage:
    uv run python -m grid_stress.report.build_app
"""

import json

import pandas as pd

from grid_stress.backtest.walk_forward import event_rows
from grid_stress.config import (
    PROJECT_ROOT,
    BacktestConfig,
    LiveConfig,
    load_backtest_config,
    load_data_config,
    load_events_config,
    load_live_config,
)
from grid_stress.live.score import accuracy, trading
from grid_stress.models.evaluate import warning_scores
from grid_stress.report.build_report import (
    accuracy_table,
    battery_numbers,
    headline_numbers,
    peak_size,
    second_rule_numbers,
)
from grid_stress.report.live_section import (
    day_sentence,
    error_table,
    trade_table,
    warning_sentence,
)
from grid_stress.report.pieces import percent

APP_DATA = PROJECT_ROOT / "app" / "data.json"
SERIES = ["p10", "p50", "p90", "ercot", "net_load_mw", "stress_threshold_mw"]


def alert_levels(p50: pd.Series, p90: pd.Series, stress_level: pd.Series) -> pd.Series:
    """The same rule as `levelsOf` in app.js: "warning", "watch" or "none"."""
    levels = pd.Series("none", index=p50.index)
    levels[p90 > stress_level] = "watch"
    levels[p50 > stress_level] = "warning"
    return levels


def level_numbers(hours: pd.DataFrame) -> dict[str, str]:
    """How often each level was right, and how many stressed hours had it."""
    stressed = hours["net_load_mw"] > hours["stress_threshold_mw"]
    levels = alert_levels(hours["p50"], hours["p90"], hours["stress_threshold_mw"])
    numbers = {}
    for level in ("warning", "watch"):
        scores = warning_scores(stressed, levels == level)
        numbers[f"{level}_right"] = percent(scores["precision"])
        numbers[f"{level}_caught"] = percent(scores["recall"])
    return numbers


def peak_sentence(row: pd.Series) -> str:
    level = alert_levels(
        *(pd.Series([row[name]]) for name in ("peak_p50", "peak_p90", "threshold"))
    )
    alert = {"none": "no alert", "watch": "a stress watch", "warning": "a stress warning"}
    return f"{row['lead_h']:.0f} hours ahead, our forecast gave {alert[level[0]]} for it."


def event_entry(name: str, note: str, facts: str, hours: pd.DataFrame, reasons: list) -> dict:
    """One past event: its text, its hourly lines (MW) and why the forecast was high."""
    hours = hours.sort_values("valid_time")
    lines = {column: hours[column].round().astype(int).tolist() for column in SERIES}
    times = hours["valid_time"].dt.strftime("%Y-%m-%dT%H:%M:%SZ").tolist()
    return {
        "name": name,
        "note": note,
        "facts": facts,
        "reasons": reasons,
        "hours": {"valid_time": times, **lines},
    }


def past_events(timezone: str) -> list[dict]:
    """The named events, newest first. Uri comes last: it is shown but never scored."""
    folder = load_data_config().paths.reports / "backtest"
    hours, early, summaries, drivers = (
        pd.read_parquet(folder / f"{name}.parquet")
        for name in ("hours", "early_hours", "events", "drivers")
    )
    summaries = summaries.set_index("event")
    entries, unscored = [], []
    for event in load_events_config().events:
        if event.load_shed:
            facts = "The model had only six weeks of earlier data, so this one is not scored."
            unscored.append(event_entry(event.name, event.note, facts, early, []))
            continue
        during = hours[event_rows(hours["valid_time"], event, timezone)]
        top = drivers[drivers["event"] == event.name].head(3)
        reasons = [{"text": row.reason, "gw": round(row.mw / 1000, 1)} for row in top.itertuples()]
        peak = summaries.loc[event.name]
        facts = f"{peak_size(peak, timezone)} {peak_sentence(peak)}"
        entries.append(event_entry(event.name, event.note, facts, during, reasons))
    return entries[::-1] + unscored


def live_test(live: LiveConfig, settings: BacktestConfig) -> str:
    """The live score as HTML, or an empty text before the first scored day."""
    folder = live.files.scores
    if not (folder / "hours.parquet").exists():
        return ""
    days = pd.read_csv(folder / "days.csv", index_col="day", parse_dates=["day"])["status"]
    hours = pd.read_parquet(folder / "hours.parquet")
    scores = accuracy(hours)
    trades = trade_table(trading(hours, settings, live.scoring))
    return (
        f"<p>{day_sentence(days, live.scoring)}</p>{error_table(scores)}"
        f"<p>{warning_sentence(scores)}</p>{trades}"
    )


def main() -> None:
    config, live, settings = load_data_config(), load_live_config(), load_backtest_config()
    folder = config.paths.reports / "backtest"
    hours = pd.read_parquet(folder / "hours.parquet")
    numbers = (
        level_numbers(hours)
        | headline_numbers(hours, pd.read_parquet(folder / "events.parquet"))
        | second_rule_numbers(pd.read_parquet(folder / "disagreement_result.parquet"))
        | battery_numbers(pd.read_parquet(folder / "battery_result.parquet").iloc[0])
    )
    data = {
        "first_live_day": f"{live.scoring.first_day}",
        "numbers": numbers,
        "accuracy_table": accuracy_table(hours),
        "live_test": live_test(live, settings),
        "events": past_events(config.ercot.timezone),
    }
    APP_DATA.write_text(json.dumps(data))
    print(f"{APP_DATA}: {len(data['events'])} events, {APP_DATA.stat().st_size / 1024:.0f} KB")


if __name__ == "__main__":
    main()

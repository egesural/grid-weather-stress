"""Score the saved live forecasts against what really happened, by the rules fixed beforehand.

Live step 4, run on the laptop whenever a new score is wanted (it needs the ERCOT key). It reads
the forecasts from the branch `live` on GitHub, downloads the measured values, ERCOT's own
forecast and the prices, and saves two tables for the report: hours.parquet and days.csv.

Usage:
    uv run python -m grid_stress.live.score
"""

import logging
import subprocess
from datetime import date, timedelta
from functools import partial
from io import StringIO

import numpy as np
import pandas as pd
from dotenv import load_dotenv

from grid_stress.backtest.battery import USUAL, daily_tables, our_plans, rival_plans
from grid_stress.backtest.disagreement import direction, rule_value
from grid_stress.backtest.events import hourly_prices
from grid_stress.backtest.value import farm_hours
from grid_stress.config import (
    PROJECT_ROOT,
    BacktestConfig,
    DataConfig,
    LiveScoring,
    load_backtest_config,
    load_data_config,
    load_live_config,
)
from grid_stress.data.build_dataset import HOUR, ercot_net_load, newest_forecast, read_ercot
from grid_stress.data.ercot import API_REPORTS, fetch_api_day, fetch_price_day, with_retries
from grid_stress.models.baselines import blend
from grid_stress.models.evaluate import coverage, mae, warning_scores

MEASURED = ["net_load_mw", "ercot", "produced_mwh", "sold_mwh", "da_price", "rt_price"]


# ---------- which days count ----------


def git(*arguments: str) -> str:
    command = ["git", *arguments]
    return subprocess.run(
        command, cwd=PROJECT_ROOT, check=True, capture_output=True, text=True
    ).stdout


def read_log(branch: str) -> tuple[dict[date, pd.DataFrame], dict[date, list[pd.Timestamp]]]:
    """Every saved forecast on GitHub, and when its file was saved or changed."""
    git("fetch", "--quiet", "origin", branch)
    remote = f"origin/{branch}"
    forecasts, saved = {}, {}
    for path in git("ls-tree", "-r", "--name-only", remote, "forecasts/").split():
        if not path.endswith(".csv"):
            continue
        day = date.fromisoformat(path.removeprefix("forecasts/").removesuffix(".csv"))
        text = StringIO(git("show", f"{remote}:{path}"))
        forecasts[day] = pd.read_csv(text, parse_dates=["issue_time", "valid_time"])
        times = git("log", "--format=%cI", remote, "--", path).split()
        saved[day] = [pd.Timestamp(time) for time in times]
    return forecasts, saved


def last_complete_day(now: pd.Timestamp, config: DataConfig) -> date:
    """Newest day that can be scored: the day after it is over and ERCOT has posted its load.

    Waiting one more day gives ERCOT time to publish the last hours and correct the others.
    """
    local = now.tz_convert(config.ercot.timezone)
    return (local - config.ercot.load_publish_hour_local * HOUR).date() - timedelta(days=2)


def day_status(
    day: date, saved: dict[date, list[pd.Timestamp]], last_scored: date, timezone: str
) -> str:
    """Only a forecast saved once, before its day began, may be scored."""
    if day not in saved:
        return "missed"
    if len(saved[day]) > 1:
        return "changed after saving"
    if saved[day][0] >= pd.Timestamp(day, tz=timezone):
        return "saved too late"
    return "scored" if day <= last_scored else "waiting for data"


def list_days(
    saved: dict[date, list[pd.Timestamp]], now: pd.Timestamp, first_day: date, config: DataConfig
) -> pd.Series:
    """The status of every day since the start, up to the last one that has begun."""
    timezone = config.ercot.timezone
    today = now.tz_convert(timezone).date()
    days = pd.date_range(first_day, today, freq="D").date
    last_scored = last_complete_day(now, config)
    status = [day_status(day, saved, last_scored, timezone) for day in days]
    return pd.Series(status, index=pd.Index(days, name="day"), name="status", dtype=object)


# ---------- what really happened ----------


def download(first: date, last: date, config: DataConfig) -> None:
    """ERCOT reports and prices needed to score the days from `first` to `last`."""
    # The day before holds ERCOT's forecast, the day after the last measured hours.
    for day in pd.date_range(first - timedelta(days=1), last + timedelta(days=1)).date:
        for name in API_REPORTS:
            with_retries(partial(fetch_api_day, name, day, config), f"{name} {day}", config)
    for day in pd.date_range(first, last).date:
        for market in ("dam", "rtm"):
            with_retries(partial(fetch_price_day, market, day, config), f"{market} {day}", config)


def add_outcomes(
    forecasts: pd.DataFrame,
    past_wind: pd.Series,
    config: DataConfig,
    settings: BacktestConfig,
    scoring: LiveScoring,
) -> pd.DataFrame:
    """Each forecast hour with its measured value, ERCOT's forecast and the farm's revenue.

    `past_wind` is measured wind before the live period: the farm's size needs a year of it.
    """
    actuals, reports = read_ercot(config)
    prices = pd.DataFrame({"da": hourly_prices(config, "dam"), "rt": hourly_prices(config, "rtm")})
    hours = forecasts.reset_index(drop=True)
    hours["horizon_h"] = ((hours["valid_time"] - hours["issue_time"]) / HOUR).astype(int)
    hours["net_load_mw"] = hours["valid_time"].map(actuals["net_load_mw"])
    hours["ercot"] = ercot_net_load(reports, hours)
    hours["blend"] = blend(hours["p50"], hours["ercot"])

    wind_forecast = newest_forecast(reports["wind"], hours)
    wind = actuals["wind_mw"].combine_first(past_wind)
    farm = farm_hours(hours, wind_forecast, wind, prices, settings.farm)
    hours = hours.join(farm.drop(columns="valid_time"))
    share, capacity_mw = settings.disagreement.change_share, settings.farm.capacity_mw
    action = direction(hours, scoring.disagreement_mw, both_ways=True)
    hours["value_disagreement"] = rule_value(hours, action, share, capacity_mw)
    always_more = pd.Series(-1, index=hours.index)
    hours["value_always_more"] = rule_value(hours, always_more, share, capacity_mw)
    return hours.dropna(subset=MEASURED)


# ---------- the score ----------


def accuracy(hours: pd.DataFrame) -> dict[str, float]:
    """Average errors in MW, the share inside the band, and the warnings."""
    stressed = hours["net_load_mw"] > hours["stress_threshold_mw"]
    scores = {
        "hours": len(hours),
        "stressed_hours": int(stressed.sum()),
        "warned_hours": int(hours["warned_ours"].sum()),
        "coverage": coverage(hours["net_load_mw"], hours["p10"], hours["p90"]),
        **warning_scores(stressed, hours["warned_ours"]),
    }
    for name in ("p50", "ercot", "blend"):
        scores[f"mae_{name}"] = mae(hours["net_load_mw"], hours[name])
        scores[f"mae_stressed_{name}"] = mae(
            hours.loc[stressed, "net_load_mw"], hours.loc[stressed, name]
        )
    return scores


def trading(
    hours: pd.DataFrame, settings: BacktestConfig, scoring: LiveScoring
) -> dict[str, float]:
    """Extra revenue (USD) of each paper trading rule compared with its usual plan."""
    tables = daily_tables(hours)
    plan = f"{scoring.battery_hours_from}, {scoring.battery_days}"
    battery = our_plans(tables, settings.battery)[plan]
    usual = rival_plans(tables, settings.battery)[USUAL]
    return {
        "farm_warnings": hours["value_ours"].sum(),
        "farm_disagreement": hours["value_disagreement"].sum(),
        "farm_always_more": hours["value_always_more"].sum(),
        "farm_usual_revenue": hours["usual_revenue"].sum(),
        "battery": (battery - usual).sum(),
        "battery_usual_revenue": usual.sum(),
        "battery_days": len(usual),  # a battery day needs all of its hours
    }


def main() -> None:
    load_dotenv(PROJECT_ROOT / ".env")
    # gridstatus prints every request unless its logger already has a handler.
    logging.getLogger("gridstatus").addHandler(logging.NullHandler())
    config, settings, live = load_data_config(), load_backtest_config(), load_live_config()
    past_wind = pd.read_parquet(config.paths.processed / "actuals.parquet")["wind_mw"]
    # A folder of its own, so the backtest's data stays exactly as it was.
    paths = config.paths.model_copy(update={"raw_ercot": live.files.raw_ercot})
    config = config.model_copy(update={"paths": paths})

    forecasts, saved = read_log(live.scoring.branch)
    days = list_days(saved, pd.Timestamp.now(tz="UTC"), live.scoring.first_day, config)
    live.files.scores.mkdir(parents=True, exist_ok=True)
    print(days.value_counts().to_string() if len(days) else "The first day has not begun yet.")
    to_score = days.index[days == "scored"]
    if to_score.empty:
        print("No day can be scored yet.")
        days.to_csv(live.files.scores / "days.csv")
        return

    download(to_score[0], to_score[-1], config)
    chosen = pd.concat([forecasts[day] for day in to_score])
    hours = add_outcomes(chosen, past_wind, config, settings, live.scoring)
    if len(hours) < len(chosen):
        print(f"{len(chosen) - len(hours)} hours left out: ERCOT data is missing")
    has_hours = [forecasts[day]["issue_time"].isin(hours["issue_time"]).any() for day in to_score]
    days[to_score[~np.array(has_hours)]] = "ERCOT data missing"
    days.to_csv(live.files.scores / "days.csv")
    hours.to_parquet(live.files.scores / "hours.parquet", index=False)
    results = accuracy(hours) | trading(hours, settings, live.scoring)
    print(pd.Series(results).round(2).to_string())


if __name__ == "__main__":
    main()

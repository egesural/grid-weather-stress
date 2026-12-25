"""Download ERCOT load, wind, solar, ERCOT's own forecasts and hub prices as Parquet.

Pipeline step 1a. Sources (all free, via gridstatus):
- ERCOT public API archive (free key in .env), one file per publication day and report:
  load (actual system load), wind and solar (actuals + ERCOT forecasts STWPF / STPPF),
  load_forecast (ERCOT's in-use load forecast model).
- ERCOT's yearly price files (no key): day-ahead (DA) and real-time (RT) prices at one hub.

Forecast reports are re-published every hour. We keep every publication with its publish
time, so we can later rebuild exactly which ERCOT forecast was known at any issue time.
Raw files keep ERCOT's hour-START labels; build_dataset.py converts to hour end.

Usage:
    uv run python -m grid_stress.data.ercot --pilot     # first `pilot_days` only
    uv run python -m grid_stress.data.ercot             # full date range
"""

import argparse
import time
from collections.abc import Callable
from datetime import date, timedelta
from functools import partial

import pandas as pd
from dotenv import load_dotenv

from grid_stress.config import PROJECT_ROOT, DataConfig, load_data_config


def to_utc(timestamps: pd.Series) -> pd.Series:
    return timestamps.dt.tz_convert("UTC")


def clean_load(raw: pd.DataFrame) -> pd.DataFrame:
    """Actual ERCOT-wide load per hour.

    No publish time column: ERCOT posts the whole previous operating day once a day
    (about 05:50 Central). That rule lives in configs/data.yaml (load_publish_hour_local).
    """
    return pd.DataFrame(
        {
            "interval_start": to_utc(raw["Interval Start"]),
            "load_mw": raw["System Total"].astype("float32"),
        }
    )


def clean_renewable(raw: pd.DataFrame, forecast_column: str) -> pd.DataFrame:
    """System-wide wind or solar: measured output and ERCOT's forecast, per publication."""
    return pd.DataFrame(
        {
            "interval_start": to_utc(raw["Interval Start"]),
            "publish_time": to_utc(raw["Publish Time"]),
            "gen_mw": raw["GEN SYSTEM WIDE"].astype("float32"),  # missing for future hours
            "forecast_mw": raw[forecast_column].astype("float32"),
        }
    )


def clean_wind(raw: pd.DataFrame) -> pd.DataFrame:
    return clean_renewable(raw, "STWPF SYSTEM WIDE")  # short-term wind power forecast


def clean_solar(raw: pd.DataFrame) -> pd.DataFrame:
    return clean_renewable(raw, "STPPF SYSTEM WIDE")  # short-term PV power forecast


def clean_load_forecast(raw: pd.DataFrame) -> pd.DataFrame:
    """ERCOT runs several load forecast models; keep only the one it actually used."""
    in_use = raw[raw["In Use Flag"].astype(bool)]
    return pd.DataFrame(
        {
            "interval_start": to_utc(in_use["Interval Start"]),
            "publish_time": to_utc(in_use["Publish Time"]),
            "forecast_mw": in_use["System Total"].astype("float32"),
        }
    ).reset_index(drop=True)


def clean_prices(raw: pd.DataFrame, hub: str) -> pd.DataFrame:
    """One hub's prices per hour ($/MWh). RT 15-minute prices are averaged to the hour."""
    at_hub = raw[raw["Location"] == hub]
    hours = to_utc(at_hub["Interval Start"]).dt.floor("h")
    hourly = at_hub["SPP"].groupby(hours).mean().astype("float32")
    return pd.DataFrame({"interval_start": hourly.index, "price": hourly.values})


# Report name -> (ErcotAPI method, cleaning function). One raw folder per report.
API_REPORTS: dict[str, tuple[str, Callable[[pd.DataFrame], pd.DataFrame]]] = {
    "load": ("get_load_by_weather_zone", clean_load),
    "wind": ("get_wind_actual_and_forecast_hourly", clean_wind),
    "solar": ("get_solar_actual_and_forecast_hourly", clean_solar),
    "load_forecast": ("get_load_forecast_by_model", clean_load_forecast),
}


def fetch_api_day(report: str, day: date, config: DataConfig) -> None:
    """Download one report's publications posted on `day` and save them, unless saved."""
    from gridstatus.ercot_api.ercot_api import ErcotAPI  # slow import, only when needed

    out_path = config.paths.raw_ercot / report / f"{day:%Y-%m-%d}.parquet"
    if out_path.exists():
        return

    method_name, clean = API_REPORTS[report]
    start = pd.Timestamp(day, tz=config.ercot.timezone)
    raw = getattr(ErcotAPI(), method_name)(date=start, end=start + pd.Timedelta(days=1))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    clean(raw).to_parquet(out_path, index=False)


def fetch_price_year(market: str, year: int, config: DataConfig) -> None:
    """Download one year of DA ("dam") or RT ("rtm") prices at the configured hub."""
    from gridstatus import Ercot  # slow import, only when needed

    out_path = config.paths.raw_ercot / "prices" / f"{market}_{year}.parquet"
    if out_path.exists():
        return

    raw = Ercot().get_dam_spp(year) if market == "dam" else Ercot().get_rtm_spp(year)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    clean_prices(raw, config.ercot.price_hub).to_parquet(out_path, index=False)


def fetch_price_day(market: str, day: date, config: DataConfig) -> None:
    """The same prices for one operating day (needs the key). The live score uses this,
    because the yearly files are only downloaded once."""
    from gridstatus.ercot_api.ercot_api import ErcotAPI  # slow import, only when needed

    out_path = config.paths.raw_ercot / "prices" / f"{market}_{day:%Y-%m-%d}.parquet"
    if out_path.exists():
        return

    api = ErcotAPI()
    fetch = api.get_spp_day_ahead_hourly if market == "dam" else api.get_spp_real_time_15_min
    start = pd.Timestamp(day, tz=config.ercot.timezone)
    raw = fetch(date=start, end=start + pd.DateOffset(days=1))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    clean_prices(raw, config.ercot.price_hub).to_parquet(out_path, index=False)


def with_retries(fetch: Callable[[], None], label: str, config: DataConfig) -> None:
    """ERCOT's API sometimes rejects requests for a while (rate limiting). Wait and retry;
    if it keeps failing, skip. Re-running the script later fills the gap."""
    for attempt in range(1, config.ercot.download_retries + 1):
        try:
            fetch()
            return
        except Exception as error:  # gridstatus raises several error types
            print(f"  {label} attempt {attempt} failed: {error}", flush=True)
            time.sleep(attempt * config.ercot.retry_wait_s)
    print(f"  skipped {label}; re-run the script to try again", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--pilot", action="store_true", help="only the first pilot_days")
    args = parser.parse_args()

    load_dotenv(PROJECT_ROOT / ".env")  # ERCOT_API_USERNAME / PASSWORD / SUBSCRIPTION_KEY
    config = load_data_config()
    start = config.dates.start
    end = start + timedelta(days=config.dates.pilot_days - 1) if args.pilot else config.dates.end

    for year in range(start.year, end.year + 1):
        for market in ("dam", "rtm"):
            print(f"ERCOT prices {market} {year}", flush=True)
            fetch = partial(fetch_price_year, market, year, config)
            with_retries(fetch, f"{market} {year}", config)

    # One extra day: the last forecast is made on `end` and covers the day after.
    for day in pd.date_range(start, end + timedelta(days=1), freq="D").date:
        print(f"ERCOT {day}", flush=True)
        for report in API_REPORTS:
            with_retries(partial(fetch_api_day, report, day, config), f"{report} {day}", config)


if __name__ == "__main__":
    main()

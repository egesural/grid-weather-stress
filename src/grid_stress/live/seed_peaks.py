"""Fill the file of daily wind and solar peaks before the live forecast starts.

Run once on the laptop, at most a few days before the first live forecast: it needs the ERCOT
key, because the public website does not go back 30 days. The daily job then keeps the file
up to date by itself.

Usage:
    uv run python -m grid_stress.live.seed_peaks
"""

from datetime import timedelta
from functools import partial

import pandas as pd
from dotenv import load_dotenv

from grid_stress.config import (
    PROJECT_ROOT,
    load_data_config,
    load_live_config,
    load_model_config,
)
from grid_stress.data.build_dataset import (
    drop_corrupt_values,
    latest_actual,
    read_folder,
    to_hour_end,
)
from grid_stress.data.ercot import fetch_api_day, with_retries
from grid_stress.live.inputs import daily_peaks


def main() -> None:
    load_dotenv(PROJECT_ROOT / ".env")
    config, live = load_data_config(), load_live_config()
    # A folder of its own, so the backtest's data stays exactly as it was.
    paths = config.paths.model_copy(update={"raw_ercot": live.files.raw_ercot})
    config = config.model_copy(update={"paths": paths})
    window_days = load_model_config().features.capacity_window_h // 24
    yesterday = pd.Timestamp.now(tz=config.ercot.timezone).date() - timedelta(days=1)

    measured = {}
    for name in ("wind", "solar"):
        for day in pd.date_range(end=yesterday, periods=window_days, freq="D").date:
            with_retries(partial(fetch_api_day, name, day, config), f"{name} {day}", config)
        reports = to_hour_end(read_folder(live.files.raw_ercot / name))
        reports = drop_corrupt_values(reports, config.ercot.max_plausible_mw)
        measured[f"{name}_mw"] = latest_actual(reports)

    peaks = daily_peaks(pd.DataFrame(measured), config.ercot.timezone).round(0)
    peaks.to_csv(live.files.renewable_peaks)
    print(f"{len(peaks)} days, {peaks.index.min()} to {peaks.index.max()}")


if __name__ == "__main__":
    main()

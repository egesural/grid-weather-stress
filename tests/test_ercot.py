"""ERCOT cleaning: right columns, UTC timestamps, in-use forecast only, hourly prices."""

import pandas as pd

from grid_stress.data.ercot import clean_load, clean_load_forecast, clean_prices, clean_wind


def central(times: list[str]) -> pd.Series:
    return pd.Series(pd.to_datetime(times)).dt.tz_localize("US/Central")


def test_clean_load_keeps_system_total_in_utc():
    raw = pd.DataFrame(
        {"Interval Start": central(["2024-01-15 00:00"]), "System Total": [60000.0], "Coast": [1]}
    )
    clean = clean_load(raw)
    assert list(clean.columns) == ["interval_start", "load_mw"]
    assert clean["interval_start"].iloc[0] == pd.Timestamp("2024-01-15 06:00", tz="UTC")
    assert clean["load_mw"].dtype == "float32"


def test_clean_wind_uses_system_wide_stwpf():
    raw = pd.DataFrame(
        {
            "Interval Start": central(["2024-01-15 00:00"]),
            "Publish Time": central(["2024-01-14 23:55"]),
            "GEN SYSTEM WIDE": [float("nan")],  # future hour: not measured yet
            "STWPF SYSTEM WIDE": [12000.0],
            "STWPF LZ WEST": [5000.0],
        }
    )
    clean = clean_wind(raw)
    assert clean["forecast_mw"].iloc[0] == 12000.0
    assert clean["gen_mw"].isna().iloc[0]


def test_clean_load_forecast_keeps_only_the_model_in_use():
    raw = pd.DataFrame(
        {
            "Interval Start": central(["2024-01-15 00:00"] * 2),
            "Publish Time": central(["2024-01-14 09:30"] * 2),
            "Model": ["A3", "E"],
            "System Total": [61000.0, 59000.0],
            "In Use Flag": [False, True],
        }
    )
    clean = clean_load_forecast(raw)
    assert clean["forecast_mw"].tolist() == [59000.0]


def test_clean_prices_averages_15_minute_rt_prices_to_the_hour_at_one_hub():
    starts = ["2024-01-15 00:00", "2024-01-15 00:15", "2024-01-15 00:30", "2024-01-15 00:45"]
    raw = pd.DataFrame(
        {
            "Interval Start": central(starts * 2),
            "Location": ["HB_WEST"] * 4 + ["HB_HOUSTON"] * 4,
            "SPP": [10.0, 20.0, 30.0, 40.0] + [999.0] * 4,
        }
    )
    clean = clean_prices(raw, "HB_WEST")
    assert len(clean) == 1
    assert clean["price"].iloc[0] == 25.0


def test_clean_prices_keeps_utc_timestamps():
    raw = pd.DataFrame(
        {"Interval Start": central(["2024-01-15 00:00"]), "Location": ["HB_WEST"], "SPP": [10.0]}
    )
    clean = clean_prices(raw, "HB_WEST")
    assert clean["interval_start"].iloc[0] == pd.Timestamp("2024-01-15 06:00", tz="UTC")

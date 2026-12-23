"""Broken ERCOT publications never reach the dataset."""

import pandas as pd

from grid_stress.data.build_dataset import drop_corrupt_values, latest_actual

HOURS = pd.date_range("2024-08-21 06:00", periods=2, freq="h", tz="UTC")


def publication(published: str, hours: list, gen_mw: list[float]) -> pd.DataFrame:
    publish_time = pd.Timestamp(published, tz="UTC")
    return pd.DataFrame(
        {"publish_time": publish_time, "time": hours, "gen_mw": gen_mw, "forecast_mw": 18_000.0}
    )


def test_impossible_publication_loses_all_its_measurements_but_keeps_forecasts():
    good = publication("2024-08-21 08:00", list(HOURS), [19_000.0, 1_600.0])
    corrupt = publication("2024-08-21 09:00", list(HOURS), [260_000.0, 9_800.0])
    clean = drop_corrupt_values(pd.concat([good, corrupt]), max_plausible_mw=60_000)
    # 9,800 looks possible on its own, but it comes from the corrupt file.
    assert latest_actual(clean).tolist() == [19_000.0, 1_600.0]
    assert clean["forecast_mw"].notna().sum() == 4


def test_publication_listing_an_hour_twice_is_dropped():
    good = publication("2022-06-30 08:00", list(HOURS), [8_000.0, 8_500.0])
    scrambled = publication("2022-06-30 09:00", [HOURS[0], HOURS[0]], [500.0, 7_000.0])
    clean = drop_corrupt_values(pd.concat([good, scrambled]), max_plausible_mw=60_000)
    assert latest_actual(clean).tolist() == [8_000.0, 8_500.0]

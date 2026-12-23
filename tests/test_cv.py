"""Expanding-window cross-validation never lets the future into training."""

import pandas as pd
import pytest

from grid_stress.config import CV
from grid_stress.models.cv import expanding_window_folds

SMALL_CV = CV(n_folds=3, min_train_days=5, test_days=2, gap_h=6)


def make_issue_times(days: int = 15, horizons: int = 6) -> pd.Series:
    """Hourly issue times, each repeated once per horizon (like the real dataset)."""
    hours = pd.date_range("2024-01-01", periods=days * 24, freq="h", tz="UTC")
    return pd.Series(hours.repeat(horizons))


def test_training_always_ends_before_the_test_block_minus_gap():
    times = make_issue_times()
    for fold in expanding_window_folds(times, SMALL_CV):
        last_train = times.iloc[fold.train_rows].max()
        first_test = times.iloc[fold.test_rows].min()
        assert last_train < first_test - pd.Timedelta(hours=SMALL_CV.gap_h)


def test_training_window_expands_and_test_blocks_follow_each_other():
    times = make_issue_times()
    folds = expanding_window_folds(times, SMALL_CV)
    train_sizes = [len(fold.train_rows) for fold in folds]
    assert train_sizes == sorted(train_sizes) and len(set(train_sizes)) == len(folds)
    gaps_between_starts = pd.Series([fold.test_start for fold in folds]).diff().dropna()
    assert (gaps_between_starts == pd.Timedelta(days=2)).all()


def test_test_blocks_reach_the_end_of_the_data_without_overlap():
    times = make_issue_times()
    folds = expanding_window_folds(times, SMALL_CV)
    all_test_rows = [row for fold in folds for row in fold.test_rows]
    assert len(all_test_rows) == len(set(all_test_rows))  # no row tested twice
    assert times.iloc[folds[-1].test_rows].max() == times.max()


def test_too_little_data_gives_a_clear_error():
    with pytest.raises(ValueError, match="training data"):
        expanding_window_folds(make_issue_times(days=6), SMALL_CV)


def test_daily_forecasts_give_full_test_blocks_across_a_clock_change():
    local = pd.date_range("2024-02-01 10:00", periods=60, freq="D", tz="US/Central")
    times = pd.Series(local.tz_convert("UTC").repeat(24))
    cv = CV(n_folds=3, min_train_days=5, test_days=10, gap_h=48)
    for fold in expanding_window_folds(times, cv):
        assert times.iloc[fold.test_rows].nunique() == 10

"""Metrics and quantile models on tiny examples."""

import numpy as np
import pandas as pd
import pytest

from grid_stress.config import load_model_config
from grid_stress.models.diagnostics import explain
from grid_stress.models.evaluate import coverage, mae, pinball_loss, rmse, warning_scores
from grid_stress.models.linear import linear_inputs
from grid_stress.models.regression import (
    calibration_shifts,
    fit_quantile_models,
    predict_quantiles,
)

CONFIG = load_model_config()
# Two threads: on tiny data more threads only wait for each other.
CONFIG = CONFIG.model_copy(update={"lightgbm": {**CONFIG.lightgbm, "n_jobs": 2}})
NO_SHIFT = dict.fromkeys(CONFIG.target.quantiles, 0.0)


def test_point_metrics():
    actual = pd.Series([0.0, 0.0, 0.0, 0.0])
    predicted = pd.Series([1.0, -1.0, 3.0, -3.0])
    assert mae(actual, predicted) == 2.0
    assert rmse(actual, predicted) == pytest.approx(np.sqrt(5.0))


def test_pinball_loss_punishes_the_right_side():
    actual = pd.Series([10.0])
    # For P90, forecasting too low (miss by 10) costs 0.9 * 10; too high costs 0.1 * 10.
    assert pinball_loss(actual, pd.Series([0.0]), 0.9) == pytest.approx(9.0)
    assert pinball_loss(actual, pd.Series([20.0]), 0.9) == pytest.approx(1.0)


def test_coverage_counts_hours_inside_the_band():
    actual = pd.Series([1.0, 5.0, 9.0, 20.0])
    assert coverage(actual, pd.Series([0.0] * 4), pd.Series([10.0] * 4)) == 0.75


def toy_features(rows: int) -> pd.DataFrame:
    """Every input of the straight-line model, with net load driven by cooling degrees."""
    rng = np.random.default_rng(0)
    features = pd.DataFrame(0.0, index=range(rows), columns=CONFIG.linear.features)
    features["hour"] = np.arange(rows) % 24
    features["cooling_degrees"] = rng.uniform(0, 10, rows)
    features["net_load_recent"] = 40.0
    return features


def test_quantile_predictions_are_ordered_and_roughly_calibrated():
    x = toy_features(4000)
    y = 40 + 3 * x["cooling_degrees"] + np.random.default_rng(1).normal(0, 2, len(x))

    models = fit_quantile_models(x, y, CONFIG)
    predictions = predict_quantiles(models, x, NO_SHIFT, CONFIG)

    assert list(predictions.columns) == ["p10", "p50", "p90"]
    assert (predictions["p10"] <= predictions["p50"]).all()
    assert (predictions["p50"] <= predictions["p90"]).all()
    assert 0.7 < coverage(y, predictions["p10"], predictions["p90"]) < 0.9


def test_forecast_keeps_rising_beyond_the_hottest_training_day():
    # Trees alone would stop at the highest value they have seen.
    x = toy_features(4000)
    models = fit_quantile_models(x, 40 + 3 * x["cooling_degrees"], CONFIG)
    hotter = x.head(24).assign(cooling_degrees=14.0)
    hottest_seen = x.head(24).assign(cooling_degrees=10.0)
    warm, hot = (
        predict_quantiles(models, rows, NO_SHIFT, CONFIG)["p50"].mean()
        for rows in (hottest_seen, hotter)
    )
    assert hot > warm + 3


def test_gaps_in_the_inputs_do_not_break_the_linear_model():
    x = toy_features(48)
    x.loc[0, ["net_load_lag_48h", "load_last_week", "temp_cities_vs_recent"]] = np.nan
    inputs = linear_inputs(x, CONFIG.linear)
    assert inputs.notna().all().all()
    assert inputs.loc[0, "net_load_lag_48h"] == 40.0


def test_explanation_adds_up_to_the_forecast():
    x = toy_features(4000)
    x["net_load_recent"] += np.random.default_rng(2).normal(0, 3, len(x))
    models = fit_quantile_models(x, x["net_load_recent"] + 3 * x["cooling_degrees"], CONFIG)
    few = x.head(50)
    explanation = explain(models, few, CONFIG)
    total = explanation.values.sum(axis=1) + explanation.base_values
    forecast = predict_quantiles(models, few, NO_SHIFT, CONFIG)["p50"]
    # Sorting crossed quantiles can move P50 slightly.
    np.testing.assert_allclose(total, forecast, atol=0.3)


def test_calibration_widens_the_band_when_recent_days_are_harder():
    # Noise doubles in the newest 180 days, so a band learned on older days is too narrow.
    issue_times = pd.Series(pd.date_range("2024-01-01", periods=600, freq="D", tz="UTC"))
    issue_times = issue_times.repeat(5).reset_index(drop=True)
    recent = issue_times >= issue_times.max() - pd.Timedelta(days=CONFIG.calibration.days)
    x = toy_features(len(issue_times))
    noise = np.random.default_rng(1).normal(0, 1, len(x)) * np.where(recent, 4, 2)

    shifts = calibration_shifts(x, 40 + 3 * x["cooling_degrees"] + noise, issue_times, CONFIG)

    assert shifts[0.1] < -1
    assert shifts[0.9] > 1


def test_warning_scores_count_hits_and_false_alarms():
    happened = pd.Series([True, True, True, True, False])
    warned = pd.Series([True, True, True, False, True])
    assert warning_scores(happened, warned) == {"recall": 0.75, "precision": 0.75}

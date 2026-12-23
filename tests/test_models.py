"""Metrics and quantile models on tiny examples."""

import numpy as np
import pandas as pd
import pytest

from grid_stress.config import load_model_config
from grid_stress.models.evaluate import coverage, mae, pinball_loss, rmse, warning_scores
from grid_stress.models.regression import (
    calibration_shifts,
    fit_quantile_models,
    predict_quantiles,
)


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


def test_quantile_predictions_are_ordered_and_roughly_calibrated():
    rng = np.random.default_rng(0)
    x = pd.DataFrame({"x": rng.uniform(0, 10, 2000)})
    y = 3 * x["x"] + rng.normal(0, 2, 2000)
    params = {"n_estimators": 100, "learning_rate": 0.1, "verbose": -1, "random_state": 0}

    models = fit_quantile_models(x, y, [0.1, 0.5, 0.9], params)
    predictions = predict_quantiles(models, x, {0.1: 0.0, 0.5: 0.0, 0.9: 0.0})

    assert list(predictions.columns) == ["p10", "p50", "p90"]
    assert (predictions["p10"] <= predictions["p50"]).all()
    assert (predictions["p50"] <= predictions["p90"]).all()
    assert 0.7 < coverage(y, predictions["p10"], predictions["p90"]) < 0.9


def test_calibration_widens_the_band_when_recent_days_are_harder():
    # Noise doubles in the newest 180 days, so a band learned on older days is too narrow.
    config = load_model_config()
    issue_times = pd.Series(pd.date_range("2024-01-01", periods=600, freq="D", tz="UTC"))
    issue_times = issue_times.repeat(5).reset_index(drop=True)
    recent = issue_times >= issue_times.max() - pd.Timedelta(days=config.calibration.days)
    rng = np.random.default_rng(0)
    x = pd.DataFrame({"x": rng.uniform(0, 10, len(issue_times))})
    y = 3 * x["x"] + rng.normal(0, 1, len(x)) * np.where(recent, 4, 2)

    shifts = calibration_shifts(x, y, issue_times, config)

    assert shifts[0.1] < -1
    assert shifts[0.9] > 1


def test_warning_scores_count_hits_and_false_alarms():
    happened = pd.Series([True, True, True, True, False])
    warned = pd.Series([True, True, True, False, True])
    assert warning_scores(happened, warned) == {"recall": 0.75, "precision": 0.75}

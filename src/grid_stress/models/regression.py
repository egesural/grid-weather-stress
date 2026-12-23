"""LightGBM quantile regression: P10, P50 and P90 forecasts of net load.

Pipeline step 2 (model training). One model per quantile, shared by all hours of
the day (the hour is a feature): it learns from 24x more rows than one model per hour.
A quantile model with alpha = 0.9 learns a value that the real outcome stays
below 90% of the time, so P10..P90 is an 80% uncertainty band around P50.
On new data the raw band is too narrow, so each quantile is shifted by how much it
missed on recent days the model had not seen (known as conformal calibration).
"""

import lightgbm as lgb
import numpy as np
import pandas as pd

from grid_stress.config import ModelConfig


def quantile_column(quantile: float) -> str:
    """0.1 -> 'p10', 0.5 -> 'p50', 0.9 -> 'p90'."""
    return f"p{round(quantile * 100)}"


def fit_quantile_models(
    features: pd.DataFrame, target: pd.Series, quantiles: list[float], params: dict
) -> dict[float, lgb.LGBMRegressor]:
    models = {}
    for quantile in quantiles:
        model = lgb.LGBMRegressor(objective="quantile", alpha=quantile, **params)
        models[quantile] = model.fit(features, target)
    return models


def calibration_shifts(
    features: pd.DataFrame,
    target: pd.Series,
    issue_times: pd.Series,
    config: ModelConfig,
) -> dict[float, float]:
    """MW to add to each quantile, measured on the newest days of the training data.

    Models trained on the older days predict the newest ones. If the truth is above the P90
    too often there, the 90th percentile of (truth - P90) says how far P90 must move up.
    """
    start = issue_times.max() - pd.Timedelta(days=config.calibration.days)
    older = issue_times < start - pd.Timedelta(hours=config.cv.gap_h)
    newest = issue_times >= start
    quantiles = config.target.quantiles
    models = fit_quantile_models(features[older], target[older], quantiles, config.lightgbm)
    no_shift = dict.fromkeys(quantiles, 0.0)
    predictions = predict_quantiles(models, features[newest], no_shift)
    return {
        q: float(np.quantile(target[newest] - predictions[quantile_column(q)], q))
        for q in quantiles
    }


def predict_quantiles(
    models: dict[float, lgb.LGBMRegressor], features: pd.DataFrame, shifts: dict[float, float]
) -> pd.DataFrame:
    """Predictions as columns p10, p50, p90, each moved by its calibration shift.

    Separately trained quantile models can occasionally cross (P10 above P50).
    Sorting each row puts them back in order without changing the set of values.
    """
    quantiles = sorted(models)
    predictions = np.column_stack([models[q].predict(features) + shifts[q] for q in quantiles])
    predictions = np.sort(predictions, axis=1)
    columns = [quantile_column(q) for q in quantiles]
    return pd.DataFrame(predictions, columns=columns, index=features.index)

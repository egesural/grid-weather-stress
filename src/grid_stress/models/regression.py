"""LightGBM quantile regression: P10, P50 and P90 forecasts of net load.

Pipeline step 2 (model training). One model per quantile, shared by all hours of
the day (the hour is a feature): it learns from 24x more rows than one model per hour.
A quantile model with alpha = 0.9 learns a value that the real outcome stays
below 90% of the time, so P10..P90 is an 80% uncertainty band around P50.

The forecast is the average of two versions. Both use trees to correct a starting point: the
recent net load at the same hour, or a straight-line model (models/linear.py). Trees alone
pulled extreme days back towards normal ones and forecast the peaks too low.
On new data the raw band is too narrow, so each quantile is shifted by how much it
missed on recent days the model had not seen (known as conformal calibration).
"""

from typing import NamedTuple

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline

from grid_stress.config import ModelConfig
from grid_stress.models.linear import fit_linear, predict_linear


def quantile_column(quantile: float) -> str:
    """0.1 -> 'p10', 0.5 -> 'p50', 0.9 -> 'p90'."""
    return f"p{round(quantile * 100)}"


class QuantileModels(NamedTuple):
    """Two sets of trees (quantile -> model), each correcting its own starting point."""

    linear: Pipeline
    from_recent: dict[float, lgb.LGBMRegressor]
    from_linear: dict[float, lgb.LGBMRegressor]


def fit_quantile_models(
    features: pd.DataFrame, target: pd.Series, config: ModelConfig
) -> QuantileModels:
    """Trees learn what is left after each starting point."""
    linear = fit_linear(features, target, config.linear)
    starts = {
        "from_recent": features["net_load_recent"],
        "from_linear": predict_linear(linear, features, config.linear),
    }
    trees = {}
    for name, start in starts.items():
        trees[name] = {}
        for quantile in config.target.quantiles:
            model = lgb.LGBMRegressor(objective="quantile", alpha=quantile, **config.lightgbm)
            trees[name][quantile] = model.fit(features, target - start)
    return QuantileModels(linear, **trees)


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
    models = fit_quantile_models(features[older], target[older], config)
    no_shift = dict.fromkeys(quantiles, 0.0)
    predictions = predict_quantiles(models, features[newest], no_shift, config)
    return {
        q: float(np.quantile(target[newest] - predictions[quantile_column(q)], q))
        for q in quantiles
    }


def predict_quantiles(
    models: QuantileModels, features: pd.DataFrame, shifts: dict[float, float], config: ModelConfig
) -> pd.DataFrame:
    """Predictions as columns p10, p50, p90, each moved by its calibration shift.

    Separately trained quantile models can occasionally cross (P10 above P50).
    Sorting each row puts them back in order without changing the set of values.
    """
    quantiles = config.target.quantiles
    recent = features["net_load_recent"].to_numpy()
    linear = predict_linear(models.linear, features, config.linear)
    columns = []
    for q in quantiles:
        first = recent + models.from_recent[q].predict(features)
        second = linear + models.from_linear[q].predict(features)
        columns.append((first + second) / 2 + shifts[q])
    predictions = np.sort(np.column_stack(columns), axis=1)
    names = [quantile_column(q) for q in quantiles]
    return pd.DataFrame(predictions, columns=names, index=features.index)

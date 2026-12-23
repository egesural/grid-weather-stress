"""LightGBM quantile regression: P10, P50 and P90 forecasts of net load.

Pipeline step 2 (model training). One model per quantile, shared by all hours of
the day (the hour is a feature): it learns from 24x more rows than one model per hour.
A quantile model with alpha = 0.9 learns a value that the real outcome stays
below 90% of the time, so P10..P90 is an 80% uncertainty band around P50.
"""

import lightgbm as lgb
import numpy as np
import pandas as pd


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


def predict_quantiles(
    models: dict[float, lgb.LGBMRegressor], features: pd.DataFrame
) -> pd.DataFrame:
    """Predictions as columns p10, p50, p90.

    Separately trained quantile models can occasionally cross (P10 above P50).
    Sorting each row puts them back in order without changing the set of values.
    """
    quantiles = sorted(models)
    predictions = np.column_stack([models[q].predict(features) for q in quantiles])
    predictions = np.sort(predictions, axis=1)
    columns = [quantile_column(q) for q in quantiles]
    return pd.DataFrame(predictions, columns=columns, index=features.index)

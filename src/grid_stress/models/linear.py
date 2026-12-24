"""A straight-line model of net load, the starting point that the trees correct.

Pipeline step 2 (model training). Trees answer with averages of similar past hours, which
pulls extreme days back towards normal ones. A linear model keeps going up when it gets
hotter or colder than usual. Its inputs are a short list of features (configs/model.yaml)
plus waves over the day, because a hot hour in the evening differs from one at night.
"""

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler

from grid_stress.config import Linear

DEGREES = ["cooling_degrees", "heating_degrees"]


def fill_missing(features: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    """A linear model cannot skip gaps. Use the recent average, or 0 for 'compared with recent'."""
    filled = features[columns].copy()
    for column in columns:
        if column.endswith("_vs_recent"):
            filled[column] = filled[column].fillna(0)
        elif column.startswith("net_load"):
            filled[column] = filled[column].fillna(features["net_load_recent"])
        elif column.startswith("load"):
            filled[column] = filled[column].fillna(features["load_recent"])
    return filled


def linear_inputs(features: pd.DataFrame, config: Linear) -> pd.DataFrame:
    """Columns are named '<feature>' or '<feature>__<detail>', so we can explain them later."""
    inputs = fill_missing(features, config.features)
    angle = 2 * np.pi * features["hour"] / 24
    for wave in range(1, config.hour_waves + 1):
        inputs[f"hour__sin{wave}"] = np.sin(wave * angle)
        inputs[f"hour__cos{wave}"] = np.cos(wave * angle)
    for name in DEGREES:
        inputs[f"{name}__squared"] = features[name] ** 2
        for wave in range(1, config.degree_waves + 1):
            inputs[f"{name}__sin{wave}"] = features[name] * np.sin(wave * angle)
            inputs[f"{name}__cos{wave}"] = features[name] * np.cos(wave * angle)
    return inputs


def fit_linear(features: pd.DataFrame, target: pd.Series, config: Linear) -> Pipeline:
    model = make_pipeline(StandardScaler(), Ridge(config.ridge_alpha))
    return model.fit(linear_inputs(features, config), target)


def predict_linear(model: Pipeline, features: pd.DataFrame, config: Linear) -> np.ndarray:
    return model.predict(linear_inputs(features, config))


def linear_contributions(model: Pipeline, features: pd.DataFrame, config: Linear) -> pd.DataFrame:
    """MW per feature, compared with the average training hour (the same idea as SHAP)."""
    inputs = linear_inputs(features, config)
    scaler, ridge = model[0], model[1]
    parts = pd.DataFrame(
        scaler.transform(inputs) * ridge.coef_, index=inputs.index, columns=inputs.columns
    )
    return parts.T.groupby(lambda column: column.split("__")[0]).sum().T

"""Train the final model on all data and save it for the daily live forecast.

Live step 1, run on the laptop every 90 days. It trains exactly like one backtest fold
(blackout hours dropped, band calibrated on the newest days), but keeps no test days.

Usage:
    uv run python -m grid_stress.live.model
"""

from datetime import date
from pathlib import Path
from typing import NamedTuple

import joblib
import numpy as np
import pandas as pd

from grid_stress.backtest.walk_forward import drop_load_shed
from grid_stress.config import (
    ModelConfig,
    load_data_config,
    load_events_config,
    load_live_config,
    load_model_config,
)
from grid_stress.models.regression import (
    QuantileModels,
    calibration_shifts,
    fit_quantile_models,
)
from grid_stress.models.train import load_inputs


class LiveModel(NamedTuple):
    """Everything needed to make a forecast. Saved as one file."""

    models: QuantileModels
    shifts: dict[float, float]
    stress_threshold_mw: float
    feature_names: list[str]
    trained_until: date  # last issue day in the training data


def fit_live_model(data: pd.DataFrame, features: pd.DataFrame, config: ModelConfig) -> LiveModel:
    target = data["net_load_mw"]
    return LiveModel(
        models=fit_quantile_models(features, target, config),
        shifts=calibration_shifts(features, target, data["issue_time"], config),
        stress_threshold_mw=float(np.percentile(target, config.stress.percentile)),
        feature_names=list(features.columns),
        trained_until=data["issue_time"].max().date(),
    )


def save_model(model: LiveModel, path: Path) -> None:
    """Saved as a plain dict: a LiveModel saved while this file runs as a script would be
    tied to that script, and the daily job could not open it."""
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model._asdict(), path, compress=3)


def read_model(path: Path) -> LiveModel:
    return LiveModel(**joblib.load(path))


def save_typical(features: pd.DataFrame, path: Path) -> None:
    """The average training hour: explanations say how tomorrow differs from it."""
    features.mean().rename("average").rename_axis("feature").to_csv(path)


def main() -> None:
    data_config, config = load_data_config(), load_model_config()
    data, features, _ = load_inputs(data_config, config)
    data = drop_load_shed(data, load_events_config().events, data_config.ercot.timezone)
    model = fit_live_model(data, features.loc[data.index], config)

    files = load_live_config().files
    path = files.model
    save_model(model, path)
    save_typical(features.loc[data.index], files.typical)
    print(f"{path.name}: {len(data):,} hours, last issue day {model.trained_until}, ", end="")
    print(f"stress above {model.stress_threshold_mw:,.0f} MW")


if __name__ == "__main__":
    main()

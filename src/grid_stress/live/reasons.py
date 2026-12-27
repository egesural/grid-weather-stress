"""Say in plain English why tomorrow's highest hour is forecast as high or low as it is.

Part of the daily live job. It explains the finished forecast and never changes it, with the
same SHAP explanation as the backtest report (backtest/explain.py).
"""

import json
from pathlib import Path

import pandas as pd

from grid_stress.backtest.explain import drivers
from grid_stress.config import DataConfig, ModelConfig
from grid_stress.features import build_features
from grid_stress.live.model import LiveModel


def peak_reasons(
    forecast: pd.DataFrame,
    weather: pd.DataFrame,
    actuals: pd.DataFrame,
    model: LiveModel,
    typical: pd.Series,
    data_config: DataConfig,
    config: ModelConfig,
) -> dict:
    """The highest hour of the day and what moves it away from the average hour, in MW."""
    features = build_features(weather, actuals, data_config, config)
    peak = forecast["p50"].idxmax()
    table = drivers(model.models, features.loc[[peak], model.feature_names], typical, config)
    return {
        "valid_time": f"{forecast.loc[peak, 'valid_time']}",
        "average_mw": round(forecast.loc[peak, "p50"] - table["mw"].sum()),
        "reasons": [{"text": row.reason, "mw": round(row.mw)} for row in table.itertuples()],
    }


def save_reasons(reasons: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(reasons, indent=1, ensure_ascii=False))

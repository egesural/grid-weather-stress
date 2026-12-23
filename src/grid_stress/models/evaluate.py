"""Forecast accuracy metrics. Lower is better for all errors and losses.

- RMSE / MAE: error of a single (point) forecast, in MW. RMSE punishes big misses more.
- Pinball loss: the standard score for a quantile forecast. Under-forecasting is
  penalised with weight q and over-forecasting with weight 1 - q, so the best
  P90 is a value exceeded only 10% of the time.
- Coverage: share of hours where the truth fell inside the P10..P90 band (ideal: 0.80).
- Warnings: "recall" = share of stressed hours that were flagged, "precision" = share of
  flagged hours that really were stressed.
"""

import numpy as np
import pandas as pd


def rmse(actual: pd.Series, predicted: pd.Series) -> float:
    return float(np.sqrt(np.mean((actual - predicted) ** 2)))


def mae(actual: pd.Series, predicted: pd.Series) -> float:
    return float(np.mean(np.abs(actual - predicted)))


def pinball_loss(actual: pd.Series, predicted: pd.Series, quantile: float) -> float:
    error = actual - predicted
    return float(np.mean(np.maximum(quantile * error, (quantile - 1) * error)))


def coverage(actual: pd.Series, lower: pd.Series, upper: pd.Series) -> float:
    return float(np.mean((actual >= lower) & (actual <= upper)))


def warning_scores(happened: pd.Series, warned: pd.Series) -> dict[str, float]:
    """Recall and precision of a yes/no warning (NaN when there is nothing to divide by)."""
    hits = (happened & warned).sum()
    return {
        "recall": hits / happened.sum() if happened.any() else float("nan"),
        "precision": hits / warned.sum() if warned.any() else float("nan"),
    }

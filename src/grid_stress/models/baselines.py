"""Simple reference forecasts. A model is only useful if it beats these.

- Persistence: the same hour on the last day ERCOT has published (two days before the target).
- ERCOT: its own load forecast minus wind and solar forecasts, as published at issue time.
- Blend: the plain average of our P50 and ERCOT. The 50/50 weight is fixed, not fitted. ERCOT's
  forecast is never a model input; the blend only shows whether our model adds information.
"""

import pandas as pd


def persistence(features: pd.DataFrame) -> pd.Series:
    """Falls back to the recent same-hour mean where that single hour is missing."""
    return features["net_load_lag_48h"].fillna(features["net_load_recent"])


def ercot_forecast(data: pd.DataFrame) -> pd.Series:
    return data["ercot_net_load_mw"]


def blend(ours: pd.Series, ercot: pd.Series) -> pd.Series:
    return (ours + ercot) / 2

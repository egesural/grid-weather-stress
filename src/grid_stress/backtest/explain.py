"""Turn SHAP values into plain-English reasons for one forecast hour.

Backtest step 3. SHAP splits a forecast into MW per input, compared with the average hour
of the training data. We add up the inputs that tell the same story and write one short
sentence for each of the largest groups.
"""

import pandas as pd

from grid_stress.config import ModelConfig
from grid_stress.models.diagnostics import explain
from grid_stress.models.regression import QuantileModels

# Every feature belongs to the first group with a matching start of its name.
GROUPS = {
    "weather": ("temp_", "dewpoint_", "cooling_", "heating_"),
    "wind": ("wind80_", "expected_wind"),
    "sun": ("sun_", "cloud_", "expected_solar"),
    "recent": ("net_load_", "load_", "wind_", "solar_"),
    "calendar": ("hour", "year_", "weekday", "is_"),
}


def group_of(feature: str) -> str:
    for group, starts in GROUPS.items():
        if feature.startswith(starts):
            return group
    raise ValueError(f"feature '{feature}' has no explanation group")


def describe(group: str, row: pd.Series, typical: pd.Series) -> str:
    """What the forecast saw, in words, next to the average hour (what SHAP compares with)."""
    if group == "weather":
        return f"Cities at {row['temp_cities']:.0f} °C (average {typical['temp_cities']:.0f} °C)"
    if group == "wind":
        speeds = [name for name in row.index if name.startswith("wind80_") and "plants" not in name]
        speed, usual = row[speeds].mean(), typical[speeds].mean()
        return f"Wind of {speed:.1f} m/s at the wind farms (average {usual:.1f} m/s)"
    if group == "sun":
        suns = [name for name in row.index if name.startswith("sun_") and "plants" not in name]
        return f"Sunshine of {row[suns].mean():.0f} W/m² at the solar farms"
    if group == "recent":
        recent, usual = row["net_load_recent"] / 1000, typical["net_load_recent"] / 1000
        return f"Net load near {recent:.0f} GW at this hour lately (average {usual:.0f} GW)"
    return f"Time of day ({row['hour']:.0f}:00), season and weekday"


def drivers(
    models: QuantileModels, row: pd.DataFrame, typical: pd.Series, config: ModelConfig
) -> pd.DataFrame:
    """Groups of one forecast hour (a one-row table) with their MW, largest first."""
    values = pd.Series(explain(models, row, config).values[0], index=row.columns)
    table = pd.DataFrame({"mw": values.groupby(group_of).sum()})
    table["reason"] = [describe(group, row.iloc[0], typical) for group in table.index]
    return table.sort_values("mw", key=abs, ascending=False)

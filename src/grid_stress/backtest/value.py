"""What a stress warning is worth to a 50 MW West Texas wind farm.

Backtest step 2. ERCOT has no imbalance penalty: whatever a farm sold day-ahead but did not
produce, it buys back at the real-time price. So the money at risk is
(real-time price - day-ahead price) x the MWh sold day-ahead.

- Usual plan: sell the whole forecast output day-ahead.
- Warning plan: sell a fixed share less in hours with a stress warning, and sell that
  energy in real time instead. It earns more only if real-time prices end up higher.
"""

import pandas as pd

from grid_stress.config import Farm

SIGNALS = {
    "ours": "p90",  # our P90 passes the stress threshold
    "ercot": "ercot",  # ERCOT's own forecast passes it
}


def farm_scale(wind_mw: pd.Series, issue_time: pd.Series, farm: Farm) -> pd.Series:
    """Factor that turns ERCOT-wide wind (MW) into this farm's output, known at issue time.

    Texas adds wind farms every year, so the factor uses the average of the past year.
    """
    yearly_mean = wind_mw.rolling(farm.history_h, min_periods=farm.min_history_h).mean()
    # The newest wind hour is published about an hour after it ends: go back a full day.
    known_mean = (issue_time - pd.Timedelta(days=1)).map(yearly_mean)
    return farm.capacity_mw * farm.capacity_factor / known_mean


def farm_hours(
    predictions: pd.DataFrame,
    wind_forecast: pd.Series,
    wind_mw: pd.Series,
    prices: pd.DataFrame,
    farm: Farm,
) -> pd.DataFrame:
    """Farm output, prices and revenue of both plans for every hour (USD)."""
    scale = farm_scale(wind_mw, predictions["issue_time"], farm)
    hours = pd.DataFrame(
        {
            "valid_time": predictions["valid_time"],
            "sold_mwh": (wind_forecast * scale).clip(upper=farm.capacity_mw),
            "produced_mwh": (predictions["valid_time"].map(wind_mw) * scale).clip(
                upper=farm.capacity_mw
            ),
            "da_price": predictions["valid_time"].map(prices["da"]),
            "rt_price": predictions["valid_time"].map(prices["rt"]),
        }
    )
    hours["usual_revenue"] = revenue(hours, hours["sold_mwh"])
    threshold = predictions["stress_threshold_mw"]
    warnings = {name: predictions[column] > threshold for name, column in SIGNALS.items()}
    # Perfect: warned in exactly the hours that turned out stressed. Nobody can know this;
    # it shows how much a better forecast of stress could add.
    warnings["perfect"] = predictions["net_load_mw"] > threshold
    for name, warned in warnings.items():
        sold = hours["sold_mwh"] * (1 - farm.hold_back_share * warned)
        hours[f"warned_{name}"] = warned
        hours[f"value_{name}"] = revenue(hours, sold) - hours["usual_revenue"]
    return hours


def revenue(hours: pd.DataFrame, sold_mwh: pd.Series) -> pd.Series:
    """Day-ahead sale, plus or minus the difference settled at the real-time price."""
    difference = hours["produced_mwh"] - sold_mwh
    return sold_mwh * hours["da_price"] + difference * hours["rt_price"]

"""Replay history: forecast every day since 2022 with a model trained only on earlier days.

Backtest step 1. The model is retrained every 90 days, as a customer would do, and each
forecast is made by the newest model trained before that day. Uri (Feb 2021) is a special
case: only six weeks of data exist before it, so its forecast is shown but not scored.
"""

from concurrent.futures import ProcessPoolExecutor
from itertools import repeat

import lightgbm as lgb
import numpy as np
import pandas as pd

from grid_stress.config import Event, ModelConfig, WalkForward
from grid_stress.models.baselines import ercot_forecast
from grid_stress.models.cv import expanding_window_folds
from grid_stress.models.regression import fit_quantile_models, predict_quantiles
from grid_stress.models.train import run_fold


def event_rows(valid_time: pd.Series, event: Event, timezone: str) -> pd.Series:
    """True for hours inside an event. An hour belongs to the day it starts in."""
    day = (valid_time - pd.Timedelta(hours=1)).dt.tz_convert(timezone).dt.date
    return (day >= event.start) & (day <= event.end)


def drop_load_shed(data: pd.DataFrame, events: list[Event], timezone: str) -> pd.DataFrame:
    """Remove blackout hours: they would teach the model that extreme cold means low load."""
    shed = [event_rows(data["valid_time"], event, timezone) for event in events if event.load_shed]
    return data[~pd.concat(shed, axis=1).any(axis=1)] if shed else data


def walk_forward(
    data: pd.DataFrame, features: pd.DataFrame, config: ModelConfig, settings: WalkForward
) -> tuple[pd.DataFrame, dict[int, lgb.LGBMRegressor]]:
    """Out-of-sample forecasts for the whole backtest, and each fold's P50 model."""
    cv = config.cv.model_copy(update={"n_folds": settings.n_folds})
    lightgbm = {**config.lightgbm, "n_jobs": settings.threads_per_worker}
    config = config.model_copy(update={"lightgbm": lightgbm})
    folds = expanding_window_folds(data["issue_time"], cv)
    with ProcessPoolExecutor(max_workers=settings.workers) as pool:
        results = list(pool.map(run_fold, folds, repeat(data), repeat(features), repeat(config)))
    predictions = pd.concat([rows for rows, _ in results])
    models = {fold.number: model for fold, (_, model) in zip(folds, results, strict=True)}
    return predictions, models


def forecast_early_event(
    data: pd.DataFrame, features: pd.DataFrame, event: Event, config: ModelConfig, timezone: str
) -> pd.DataFrame:
    """Forecast an event from the little data before it, too short to calibrate the band."""
    test = event_rows(data["valid_time"], event, timezone)
    first_issue = data.loc[test, "issue_time"].min()
    train = data["issue_time"] < first_issue - pd.Timedelta(hours=config.cv.gap_h)
    target = data.loc[train, "net_load_mw"]
    quantiles = config.target.quantiles
    models = fit_quantile_models(features[train], target, quantiles, config.lightgbm)
    forecast = predict_quantiles(models, features[test], dict.fromkeys(quantiles, 0.0))
    rows = data.loc[test, ["issue_time", "valid_time", "horizon_h", "net_load_mw"]].assign(
        ercot=ercot_forecast(data[test]),
        stress_threshold_mw=np.percentile(target, config.stress.percentile),
    )
    return rows.join(forecast)

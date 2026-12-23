"""Train and evaluate the net load model, and log everything to MLflow.

Pipeline step 2. Steps:
1. Expanding-window cross-validation: for every fold, train on the past, predict the next
   test block, and keep those out-of-sample predictions.
2. Score them against measured net load, next to ERCOT's own forecast and persistence,
   and check how well stressed hours are flagged a day ahead.
3. Explain the newest fold's test predictions with SHAP.
4. Log settings, scores and files to MLflow.

Usage:
    uv run python -m grid_stress.models.train
    uv run mlflow ui --backend-store-uri sqlite:///mlflow.db    # then open http://127.0.0.1:5000
"""

import tempfile
from pathlib import Path

import lightgbm as lgb
import mlflow
import numpy as np
import pandas as pd

from grid_stress.config import DataConfig, ModelConfig, load_data_config, load_model_config
from grid_stress.features import build_features
from grid_stress.models.baselines import blend, ercot_forecast, persistence
from grid_stress.models.cv import Fold, expanding_window_folds
from grid_stress.models.diagnostics import explain, mean_abs_shap, save_shap_plot
from grid_stress.models.evaluate import coverage, mae, pinball_loss, rmse, warning_scores
from grid_stress.models.regression import (
    calibration_shifts,
    fit_quantile_models,
    predict_quantiles,
    quantile_column,
)

FORECASTS = ["p50", "ercot", "blend", "persistence"]


def run_fold(
    fold: Fold, data: pd.DataFrame, features: pd.DataFrame, config: ModelConfig
) -> tuple[pd.DataFrame, lgb.LGBMRegressor]:
    """Train on one fold's past, predict its test block. Also returns the P50 model."""
    train, train_features = data.iloc[fold.train_rows], features.iloc[fold.train_rows]
    train_target = train["net_load_mw"]
    models = fit_quantile_models(
        train_features, train_target, config.target.quantiles, config.lightgbm
    )
    shifts = calibration_shifts(train_features, train_target, train["issue_time"], config)
    test, test_features = data.iloc[fold.test_rows], features.iloc[fold.test_rows]
    rows = test[["issue_time", "valid_time", "horizon_h", "net_load_mw"]].assign(
        fold=fold.number,
        persistence=persistence(test_features),
        ercot=ercot_forecast(test),
        # "Stressed" is defined by the training rows only.
        stress_threshold_mw=np.percentile(train_target, config.stress.percentile),
    )
    rows = rows.join(predict_quantiles(models, test_features, shifts))
    moved = ", ".join(f"{quantile_column(q)} {shift:+,.0f}" for q, shift in shifts.items())
    print(f"fold {fold.number}: {len(train):,} hours, shifts in MW: {moved}", flush=True)
    return rows.assign(blend=blend(rows["p50"], rows["ercot"])), models[0.5]


def cross_validate(
    data: pd.DataFrame, features: pd.DataFrame, config: ModelConfig
) -> tuple[pd.DataFrame, lgb.LGBMRegressor]:
    """Out-of-sample predictions for every test row, and the newest fold's P50 model."""
    folds = expanding_window_folds(data["issue_time"], config.cv)
    results = [run_fold(fold, data, features, config) for fold in folds]
    return pd.concat([rows for rows, _ in results]), results[-1][1]


def load_inputs(
    data_config: DataConfig, config: ModelConfig
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """The dataset, its features (same rows) and the measured hourly values."""
    processed = data_config.paths.processed
    data = pd.read_parquet(processed / "dataset.parquet")
    actuals = pd.read_parquet(processed / "actuals.parquet")
    features = build_features(data, actuals, data_config, config)
    usable = features["net_load_recent"].notna()  # the very first day has no history yet
    return data[usable], features[usable], actuals


def score_group(rows: pd.DataFrame, quantiles: list[float]) -> dict[str, float]:
    """All metrics for one group of predictions."""
    actual = rows["net_load_mw"]
    lower, upper = quantile_column(quantiles[0]), quantile_column(quantiles[-1])
    losses = [pinball_loss(actual, rows[quantile_column(q)], q) for q in quantiles]
    return {
        "hours": len(rows),
        **{f"mae_{name}": mae(actual, rows[name]) for name in FORECASTS},
        **{f"rmse_{name}": rmse(actual, rows[name]) for name in FORECASTS},
        "pinball_mean": sum(losses) / len(losses),
        "coverage": coverage(actual, rows[lower], rows[upper]),
        "bias_p50": float((rows["p50"] - actual).mean()),
        "bias_ercot": float((rows["ercot"] - actual).mean()),
    }


def score(predictions: pd.DataFrame, quantiles: list[float]) -> pd.DataFrame:
    """One row of metrics for all test hours, the stressed ones, each fold and each horizon."""
    stressed = predictions["net_load_mw"] > predictions["stress_threshold_mw"]
    groups = {"all": predictions, "stressed": predictions[stressed]}
    groups |= {f"fold_{number}": rows for number, rows in predictions.groupby("fold")}
    groups |= {f"h{horizon}": rows for horizon, rows in predictions.groupby("horizon_h")}
    return pd.DataFrame({name: score_group(rows, quantiles) for name, rows in groups.items()}).T


def score_warnings(predictions: pd.DataFrame) -> pd.DataFrame:
    """How well each forecast flags stressed hours: a warning = forecast above the threshold."""
    threshold = predictions["stress_threshold_mw"]
    stressed = predictions["net_load_mw"] > threshold
    names = [*FORECASTS, "p90"]
    return pd.DataFrame(
        {name: warning_scores(stressed, predictions[name] > threshold) for name in names}
    ).T


def log_to_mlflow(
    config: ModelConfig, scores: pd.DataFrame, warnings: pd.DataFrame, files: Path
) -> str:
    """Record one MLflow run with settings, headline metrics and files. Returns its id."""
    mlflow.set_tracking_uri(f"sqlite:///{config.mlflow.tracking_db}")
    name = config.mlflow.experiment_name
    if mlflow.get_experiment_by_name(name) is None:
        mlflow.create_experiment(name, artifact_location=config.mlflow.artifacts_dir.as_uri())
    mlflow.set_experiment(name)
    with mlflow.start_run(run_name="lgbm-quantile") as run:
        mlflow.log_params({f"cv_{key}": value for key, value in config.cv.model_dump().items()})
        mlflow.log_param("calibration_days", config.calibration.days)
        mlflow.log_params({f"lgbm_{key}": value for key, value in config.lightgbm.items()})
        for group, metrics in scores.iterrows():
            mlflow.log_metrics({f"{key}_{group}": value for key, value in metrics.items()})
        for forecast, metrics in warnings.iterrows():
            mlflow.log_metrics({f"{key}_{forecast}": value for key, value in metrics.items()})
        mlflow.log_artifacts(files)
    return run.info.run_id


def main() -> None:
    config, data_config = load_model_config(), load_data_config()
    data, features, _ = load_inputs(data_config, config)

    predictions, median_model = cross_validate(data, features, config)
    scores, warnings = score(predictions, config.target.quantiles), score_warnings(predictions)
    newest_fold = predictions.index[predictions["fold"] == config.cv.n_folds]
    explanation = explain(median_model, features.loc[newest_fold])
    importance = mean_abs_shap(explanation)

    with tempfile.TemporaryDirectory() as folder:
        files = Path(folder)
        scores.to_csv(files / "scores.csv")
        warnings.to_csv(files / "stress_warnings.csv")
        predictions.to_parquet(files / "cv_predictions.parquet")
        importance.to_csv(files / "shap_importance.csv")
        save_shap_plot(explanation, files / "shap_p50.png")
        run_id = log_to_mlflow(config, scores, warnings, files)

    print(scores.round(2).T.to_string())
    print(warnings.round(2).to_string())
    print(importance.head(15).round(0).to_string())
    print(f"MLflow run: {run_id}")


if __name__ == "__main__":
    main()

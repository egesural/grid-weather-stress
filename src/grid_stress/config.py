"""Load the YAML files in configs/ into typed settings.

Every other module gets its settings from here, so no coordinates, dates, paths or
hyperparameters are hardcoded anywhere else. Pydantic checks types and catches typos
(unknown keys raise an error) the moment a config is loaded.
"""

from datetime import date, datetime
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, field_validator, model_validator

PROJECT_ROOT = Path(__file__).resolve().parents[2]
CONFIG_DIR = PROJECT_ROOT / "configs"


class Section(BaseModel):
    """Base for every config section: unknown keys are an error, not silently ignored."""

    model_config = ConfigDict(extra="forbid", frozen=True)


# ---------- data.yaml ----------


class Dates(Section):
    start: date
    end: date
    pilot_days: int

    @model_validator(mode="after")
    def start_before_end(self) -> "Dates":
        if self.start > self.end:
            raise ValueError(f"dates.start ({self.start}) is after dates.end ({self.end})")
        return self


class WeatherPoint(Section):
    name: str
    kind: Literal["load", "wind", "solar"]
    lat: float
    lon: float


class Ercot(Section):
    timezone: str
    actual_availability_lag_h: int
    load_publish_hour_local: int
    max_plausible_mw: float
    bad_hours: list[datetime]
    price_hub: str
    download_retries: int
    retry_wait_s: int


class Hrrr(Section):
    model: str
    product: str
    source: str
    long_run_cycles_utc: list[int]  # run start hours that forecast out to 48 h
    availability_lag_h: int
    variables: dict[str, str]  # short name -> Herbie search string
    wind_pairs: list[tuple[str, str]]  # (u, v) names to rotate to true east/north
    download_workers: int
    download_retries: int

    @model_validator(mode="after")
    def wind_pairs_exist(self) -> "Hrrr":
        for u, v in self.wind_pairs:
            if u not in self.variables or v not in self.variables:
                raise ValueError(f"wind pair ({u}, {v}) is not in hrrr.variables")
        return self


class Paths(Section):
    raw_ercot: Path
    raw_hrrr: Path
    processed: Path
    reports: Path
    herbie_cache: Path

    @field_validator("*", mode="after")
    @classmethod
    def make_absolute(cls, path: Path) -> Path:
        # Paths in the YAML are relative to the project root, wherever the code is run from.
        return path if path.is_absolute() else PROJECT_ROOT / path


class DataConfig(Section):
    dates: Dates
    weather_points: list[WeatherPoint]
    ercot: Ercot
    hrrr: Hrrr
    paths: Paths

    @field_validator("weather_points")
    @classmethod
    def names_unique(cls, points: list[WeatherPoint]) -> list[WeatherPoint]:
        names = [point.name for point in points]
        if len(names) != len(set(names)):
            raise ValueError("weather point names must be unique (they become column names)")
        return points


# ---------- model.yaml ----------


class Target(Section):
    issue_hour_local: int
    horizons_h: list[int]
    quantiles: list[float]

    @field_validator("quantiles")
    @classmethod
    def quantiles_valid(cls, quantiles: list[float]) -> list[float]:
        if not all(0 < q < 1 for q in quantiles) or quantiles != sorted(quantiles):
            raise ValueError("quantiles must be in (0, 1) and sorted ascending")
        if 0.5 not in quantiles:
            raise ValueError("quantiles must include 0.5 (the median is our point forecast)")
        return quantiles


class Features(Section):
    net_load_lags_h: list[int]
    recent_lags_h: list[int]
    capacity_window_h: int
    degree_base_c: float
    rated_wind_speed_ms: float


class Stress(Section):
    percentile: float


class CV(Section):
    n_folds: int
    min_train_days: int
    test_days: int
    gap_h: int


class Linear(Section):
    features: list[str]
    hour_waves: int
    degree_waves: int
    ridge_alpha: float


class Calibration(Section):
    days: int


class Mlflow(Section):
    tracking_db: Path
    artifacts_dir: Path
    experiment_name: str

    @field_validator("tracking_db", "artifacts_dir", mode="after")
    @classmethod
    def make_absolute(cls, path: Path) -> Path:
        return path if path.is_absolute() else PROJECT_ROOT / path


class ModelConfig(Section):
    target: Target
    features: Features
    stress: Stress
    cv: CV
    lightgbm: dict  # passed straight to LightGBM, so we don't re-declare every parameter
    linear: Linear
    calibration: Calibration
    mlflow: Mlflow

    @model_validator(mode="after")
    def gap_covers_horizon(self) -> "ModelConfig":
        # The train/test gap must be at least the longest horizon, otherwise the last
        # training targets overlap the first test hours (a subtle form of leakage).
        if self.cv.gap_h < max(self.target.horizons_h):
            raise ValueError("cv.gap_h must be >= the longest forecast horizon")
        return self


# ---------- events.yaml ----------


class Event(Section):
    name: str
    start: date
    end: date
    note: str
    load_shed: bool = False  # blackouts: measured load is not real demand

    @model_validator(mode="after")
    def start_before_end(self) -> "Event":
        if self.start > self.end:
            raise ValueError(f"event '{self.name}': start is after end")
        return self


class Detection(Section):
    percentile: float
    min_days_apart: int


class EventsConfig(Section):
    events: list[Event]
    detection: Detection


# ---------- backtest.yaml ----------


class WalkForward(Section):
    n_folds: int
    workers: int
    threads_per_worker: int


class Farm(Section):
    capacity_mw: float
    capacity_factor: float
    history_h: int
    min_history_h: int
    hold_back_share: float

    @field_validator("capacity_factor", "hold_back_share")
    @classmethod
    def is_share(cls, value: float) -> float:
        if not 0 < value <= 1:
            raise ValueError("must be a share between 0 and 1")
        return value


class Disagreement(Section):
    thresholds_mw: list[float]
    both_ways: list[bool]
    change_share: float


class Battery(Section):
    power_mw: float
    duration_h: int
    efficiency: float
    hours_from: list[Literal["p50", "blend"]]
    days: list[Literal["every day", "stress warning", "our peak above ERCOT"]]


class Holdout(Section):
    test_start: date
    resamples: int
    random_state: int


class BacktestConfig(Section):
    walk_forward: WalkForward
    farm: Farm
    disagreement: Disagreement
    battery: Battery
    holdout: Holdout


# ---------- live.yaml ----------


class LiveFiles(Section):
    model: Path
    typical: Path
    forecasts: Path
    reasons: Path
    renewable_peaks: Path
    raw_ercot: Path
    scores: Path

    @field_validator("*", mode="after")
    @classmethod
    def make_absolute(cls, path: Path) -> Path:
        return path if path.is_absolute() else PROJECT_ROOT / path


class LiveInputs(Section):
    history_days: int
    publication_window_h: int


class LiveScoring(Section):
    branch: str
    first_day: date
    disagreement_mw: float
    battery_hours_from: Literal["p50", "blend"]
    battery_days: Literal["every day", "stress warning", "our peak above ERCOT"]
    enough_days: int
    chart_days: int
    log_url: str


class LiveConfig(Section):
    files: LiveFiles
    inputs: LiveInputs
    scoring: LiveScoring
    replay_days: int


# ---------- loaders ----------


def _read_yaml(path: Path) -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


def load_data_config(path: Path = CONFIG_DIR / "data.yaml") -> DataConfig:
    return DataConfig(**_read_yaml(path))


def load_model_config(path: Path = CONFIG_DIR / "model.yaml") -> ModelConfig:
    return ModelConfig(**_read_yaml(path))


def load_events_config(path: Path = CONFIG_DIR / "events.yaml") -> EventsConfig:
    return EventsConfig(**_read_yaml(path))


def load_backtest_config(path: Path = CONFIG_DIR / "backtest.yaml") -> BacktestConfig:
    return BacktestConfig(**_read_yaml(path))


def load_live_config(path: Path = CONFIG_DIR / "live.yaml") -> LiveConfig:
    return LiveConfig(**_read_yaml(path))

"""The real config files load, and bad values are rejected early."""

import pytest
import yaml
from pydantic import ValidationError

from grid_stress.config import (
    PROJECT_ROOT,
    load_data_config,
    load_events_config,
    load_model_config,
)


def write_yaml(tmp_path, data: dict):
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(data))
    return path


def read_real(name: str) -> dict:
    return yaml.safe_load((PROJECT_ROOT / "configs" / name).read_text())


def test_data_config_loads():
    config = load_data_config()
    assert config.dates.start < config.dates.end
    assert {point.kind for point in config.weather_points} == {"load", "wind", "solar"}


def test_model_config_loads():
    config = load_model_config()
    assert config.target.horizons_h == list(range(15, 39))  # next operating day
    assert config.target.quantiles == [0.1, 0.5, 0.9]


def test_events_config_loads():
    events = load_events_config().events
    assert len(events) > 0
    assert all(event.start <= event.end for event in events)


def test_paths_are_absolute_and_inside_project():
    paths = load_data_config().paths
    assert paths.raw_ercot.is_absolute()
    assert paths.raw_ercot.is_relative_to(PROJECT_ROOT)


def test_unknown_key_is_rejected(tmp_path):
    raw = read_real("data.yaml")
    raw["ercot"]["price_hubb"] = "HB_WEST"  # typo
    with pytest.raises(ValidationError):
        load_data_config(write_yaml(tmp_path, raw))


def test_duplicate_weather_point_names_are_rejected(tmp_path):
    raw = read_real("data.yaml")
    raw["weather_points"].append(dict(raw["weather_points"][0]))
    with pytest.raises(ValidationError):
        load_data_config(write_yaml(tmp_path, raw))


def test_unknown_weather_point_kind_is_rejected(tmp_path):
    raw = read_real("data.yaml")
    raw["weather_points"][0]["kind"] = "nuclear"
    with pytest.raises(ValidationError):
        load_data_config(write_yaml(tmp_path, raw))


def test_cv_gap_shorter_than_horizon_is_rejected(tmp_path):
    # A gap shorter than the longest horizon would leak test targets into training.
    raw = read_real("model.yaml")
    raw["cv"]["gap_h"] = 24
    with pytest.raises(ValidationError):
        load_model_config(write_yaml(tmp_path, raw))


def test_event_ending_before_it_starts_is_rejected(tmp_path):
    raw = read_real("events.yaml")
    raw["events"][0]["end"] = "2000-01-01"
    with pytest.raises(ValidationError):
        load_events_config(write_yaml(tmp_path, raw))

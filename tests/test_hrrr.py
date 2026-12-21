"""HRRR timing and processing on small synthetic inputs (no downloads)."""

from datetime import date

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from grid_stress.config import load_data_config, load_model_config
from grid_stress.data.hrrr import (
    hrrr_projection,
    interpolate_to_points,
    issue_cycle,
    issue_time_utc,
    leads_for_day,
    rotate_to_earth,
)

# Same projection settings as real HRRR files; first grid point and size chosen so
# the synthetic grid covers all of Texas.
HRRR_ATTRS = {
    "GRIB_Latin1InDegrees": 38.5,
    "GRIB_Latin2InDegrees": 38.5,
    "GRIB_LaDInDegrees": 38.5,
    "GRIB_LoVInDegrees": 262.5,
    "GRIB_latitudeOfFirstGridPointInDegrees": 28.0,
    "GRIB_longitudeOfFirstGridPointInDegrees": 255.0,  # = -105.0
    "GRIB_DxInMetres": 3000.0,
    "GRIB_DyInMetres": 3000.0,
}
LONG_RUNS = [0, 6, 12, 18]


def test_issue_time_follows_daylight_saving():
    # 10:00 Central is 16:00 UTC in winter (CST) and 15:00 UTC in summer (CDT).
    assert issue_time_utc(date(2024, 1, 15), 10, "US/Central").hour == 16
    assert issue_time_utc(date(2024, 7, 15), 10, "US/Central").hour == 15


def test_issue_cycle_is_the_newest_published_48h_run():
    issue = pd.Timestamp("2024-01-15 16:00", tz="UTC")
    assert issue_cycle(issue, LONG_RUNS, lag_h=2) == pd.Timestamp("2024-01-15 12:00", tz="UTC")


def test_a_run_that_is_not_published_yet_is_not_used():
    # The 12Z run is only usable from 14Z; at 13Z we must fall back to 06Z.
    issue = pd.Timestamp("2024-01-15 13:00", tz="UTC")
    assert issue_cycle(issue, LONG_RUNS, lag_h=2) == pd.Timestamp("2024-01-15 06:00", tz="UTC")


def test_leads_cover_the_next_operating_day_and_stay_within_48h():
    config = load_data_config()
    target = load_model_config().target
    for day in [date(2024, 1, 15), date(2024, 7, 15)]:
        cycle, leads = leads_for_day(day, config, target.horizons_h, target.issue_hour_local)
        issue = issue_time_utc(day, target.issue_hour_local, config.ercot.timezone)
        valid_times = [cycle + pd.Timedelta(hours=lead) for lead in leads]
        assert valid_times == [issue + pd.Timedelta(hours=h) for h in target.horizons_h]
        assert cycle + pd.Timedelta(hours=config.hrrr.availability_lag_h) <= issue
        assert max(leads) <= 48


def test_bilinear_interpolation_is_exact_for_a_linear_field():
    # Bilinear interpolation reproduces any field that is linear in x and y exactly,
    # so the result tells us the projection and coordinates are set up correctly.
    proj = hrrr_projection(HRRR_ATTRS)
    x0, y0 = proj(-105.0, 28.0)
    x = x0 + np.arange(600) * 3000.0
    y = y0 + np.arange(600) * 3000.0
    xx, yy = np.meshgrid(x, y)
    field = xr.DataArray(2.0 * xx + 3.0 * yy, dims=("y", "x"), attrs=HRRR_ATTRS)

    points = load_data_config().weather_points
    lats = np.array([point.lat for point in points])
    lons = np.array([point.lon for point in points])
    result = interpolate_to_points(field, lats, lons)

    target_x, target_y = proj(lons, lats)
    np.testing.assert_allclose(result, 2.0 * target_x + 3.0 * target_y, rtol=1e-6)


def test_rotation_does_nothing_at_central_longitude():
    u, v = np.array([5.0]), np.array([-2.0])
    u_east, v_north = rotate_to_earth(u, v, np.array([-97.5]), HRRR_ATTRS)
    np.testing.assert_allclose([u_east[0], v_north[0]], [5.0, -2.0], rtol=1e-6)


def test_rotation_keeps_wind_speed():
    u, v = np.array([5.0, 0.0]), np.array([-2.0, 7.0])
    u_east, v_north = rotate_to_earth(u, v, np.array([-103.0, -95.0]), HRRR_ATTRS)
    assert np.hypot(u_east, v_north) == pytest.approx(np.hypot(u, v), rel=1e-6)

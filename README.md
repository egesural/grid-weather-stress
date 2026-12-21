# Grid-Weather Stress

Probabilistic **day-ahead forecasts of ERCOT system net load** (load − wind − solar) from NOAA
HRRR weather forecasts, with P10/P50/P90 bands and SHAP explanations, backtested on every
extreme Texas grid event since 2021 (Winter Storm Uri onwards).

The forecast is issued daily at **10:00 Central**, the ERCOT day-ahead market bid deadline, for
every hour of the next operating day (15–38 h ahead). The final output is a one-page HTML
backtest report: forecast vs actual during each event, early-warning lead time, plain-English
weather drivers, and the value of the forecast for a hypothetical 50 MW West Texas wind farm.

**Status:** Phase 0 (scaffolding).

## Setup

```bash
uv sync                      # creates .venv with Python 3.12 and all dependencies
cp .env.example .env         # then fill in your free ERCOT API credentials
```

Free data only: ERCOT public API (free key from apiexplorer.ercot.com) and HRRR from NOAA Open
Data on AWS (no account needed). Bulk HRRR extraction runs on GitHub Actions, so only small
Parquet files ever reach your machine.

## Checks

```bash
uv run ruff check . && uv run ruff format --check . && uv run pytest
```

## Layout

```
configs/      data.yaml (dates, weather points, HRRR variables), model.yaml, events.yaml
src/grid_stress/
  config.py   typed settings loaded from configs/
  models/     expanding-window CV, LightGBM quantile regression, metrics
tests/        pytest on small synthetic data
```

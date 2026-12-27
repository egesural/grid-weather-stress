# Grid-Weather Stress

Probabilistic **day-ahead forecasts of ERCOT system net load** (load − wind − solar) from NOAA
HRRR weather forecasts, with P10/P50/P90 bands and SHAP explanations, backtested on every
extreme Texas grid event since 2021 (Winter Storm Uri onwards).

The forecast is issued daily at **10:00 Central**, the ERCOT day-ahead market bid deadline, for
every hour of the next operating day (15–38 h ahead). The final output is a one-page HTML
backtest report: forecast vs actual during each event, early-warning lead time, plain-English
weather drivers, and the value of the forecast for a hypothetical 50 MW West Texas wind farm.

**Status:** data, model, event backtest and one-page report are done.

## Results so far

Out-of-sample on the newest 360 days (Dec 2025 to Nov 2026), forecasts made at 10:00 for every
hour of the next day. Mean absolute error in MW, lower is better:

| Forecast | All hours | Stressed hours |
|---|---|---|
| Same hour, last known day | 6,455 | 5,997 |
| This model (P50) | 2,568 | 2,762 |
| ERCOT's own forecast | 2,645 | 2,151 |
| 50/50 average of this model and ERCOT | **2,049** | **2,134** |

On its own the model is 3% better than ERCOT, and the plain average of the two is 23% better. In
stressed hours (net load above the training data's 95th percentile) ERCOT alone is clearly better
than the model alone, and about equal to the average.

The P10-P90 band holds 81% of all hours (the goal is 80%) and 76% of stressed hours.

### Backtest: March 2022 to November 2026

The model is retrained every 90 days on earlier data only and forecasts every following day.

- **Warnings:** P90 flagged 96% of stressed hours a day ahead, and 57% of its warnings were right
  (ERCOT's forecast: 87% and 84%).
- **Accuracy:** the 50/50 average had an 18% smaller error than ERCOT (1,980 vs 2,429 MW).
- **Peaks:** in all 10 named events the peak hour was flagged, and in 6 of them the peak was inside
  the P10-P90 band.
- **Value:** a 50 MW wind farm that sold half as much day-ahead on warnings would have **lost**
  about $468,000. The day-ahead price already includes the stress risk: even perfect knowledge of
  the stressed hours would have lost money with this rule.

- **Second rule:** acting only when our forecast differs from ERCOT's by more than 5 GW was chosen on
  2022-2024 and tested on 2025-2026. It earned $80,000, but the 90% range includes zero, and
  selling more day-ahead in every hour earned more ($206,000) without any forecast. Not proof of value.

- **Battery:** a 50 MW, 2-hour battery that traded in real time on days when our forecast peak was above
  ERCOT's earned $93,000 less than simply trading day-ahead (2025-2026). ERCOT's free forecast was
  also as good as ours for choosing day-ahead hours.

Both of these were first tested with an older model and repeated after improving it, so 2025-2026 is no
longer a fresh test for trading rules.

Winter Storm Uri is shown in the report but not scored: only six weeks of data come before it.

## Setup

```bash
uv sync                      # creates .venv with Python 3.12 and all dependencies
cp .env.example .env         # then fill in your free ERCOT API credentials
```

Free data only: ERCOT public API (free key from apiexplorer.ercot.com) and HRRR from NOAA Open
Data on AWS (no account needed). Bulk HRRR extraction runs on GitHub Actions, so only small
Parquet files ever reach your machine.

## Run

```bash
uv run python -m grid_stress.data.ercot            # ERCOT data (hours, the API is rate limited)
gh release download data-hrrr -D data/raw/hrrr/bundles   # ready-made HRRR extracts
uv run python -m grid_stress.data.build_dataset
uv run python -m grid_stress.models.train          # about 4 minutes, logs to MLflow
uv run python -m grid_stress.backtest.run          # about 6 minutes, replays every day since 2022
uv run python -m grid_stress.backtest.disagreement # the second selling rule
uv run python -m grid_stress.backtest.battery      # the battery plans
uv run python -m grid_stress.report.build_report   # writes data/reports/backtest_report.html
```

### Live forecast

Every day after 10:00 Central, GitHub Actions forecasts the next day and saves it on the
[`live` branch](https://github.com/egesural/grid-weather-stress/tree/live), before that day begins.
The rules for judging it were written there before the first forecast counted (26 December 2026).

```bash
uv run python -m grid_stress.live.model            # train on all data and save the model
uv run python -m grid_stress.live.seed_peaks       # once: recent wind and solar peaks
uv run python -m grid_stress.live.replay           # check: past days must match the backtest
uv run python -m grid_stress.live.forecast         # daily after 10:00 Central: forecast tomorrow
uv run python -m grid_stress.live.score            # any time: score the saved forecasts
```

The daily job needs no ERCOT key. It uses only data published by 10:00, saves each forecast once
before the forecast day begins, and never fills in a missed day. Next to each forecast it saves the main
reasons for the day's highest hour (`reasons/`), for the app.

After retraining, upload `data/live/model.joblib` and `data/live/typical.csv` together to the release
`live-model`.

Scoring runs on your own machine and needs the key. A day can be scored two days later, after 06:00
Central, when ERCOT has published all of its numbers. It counts only forecasts that were saved once and in
time, and lists the others. Run `build_report` afterwards to update the report's live section.

### App

A small web page with the daily forecast, the past events and the results. It needs no server of its own:
it reads the newest forecasts straight from the `live` branch.

```bash
uv run python -m grid_stress.report.build_app      # past events and results, after a new backtest or score
python3 -m http.server 8898 --directory app        # then open http://localhost:8898
```

## Checks

```bash
uv run ruff check . && uv run ruff format --check . && uv run pytest
```

## Layout

```
configs/      data.yaml (dates, weather points, HRRR variables), model.yaml, events.yaml,
              backtest.yaml (replay, wind farm and battery settings), live.yaml
src/grid_stress/
  config.py   typed settings loaded from configs/
  data/       ERCOT and HRRR download, cleaning, alignment
  features.py model inputs, using only what was known at issue time
  models/     expanding-window CV, LightGBM quantile regression, baselines, metrics, SHAP
  backtest/   extreme events, walk-forward replay, wind farm and battery value,
              plain-English drivers
  live/       the daily live forecast, its check against the backtest, and its score
  report/     the one-page HTML report, and the data for the app
app/          the web app: one page, one style file, one script
tests/        pytest on small synthetic data
```

# Live forecasts

One file per day in `forecasts/`, named after the day it forecasts. Each is made after 10:00 Central
the day before, from data published by 10:00, and saved here before the forecast day begins. The
date of the commit shows when it arrived. The code is on the branch `main`.

`valid_time` is the end of the hour, in UTC. Net load (demand minus wind and solar) is in MW.
`renewable_peaks.csv` holds the highest wind and solar hour of each recent day, a model input.

## Rules, written on 24 December 2026, before the first day that counts

1. **Start:** the first day that counts is **26 December 2026**. Earlier files are tests.
2. **No changes:** a saved forecast is never edited. A missed day is never filled in afterwards; it is
   reported as missed.
3. **Model:** the design stays the same. It is only retrained on newer data, about every 90 days.
   `model_trained_until` in each file shows which data it had.
4. **Compared:** our P50, ERCOT's own forecast as published by 10:00, and the 50/50 average of the two.
5. **Measured:** average error in MW over all hours and over stressed hours (measured net load above
   `stress_threshold_mw`); the share of hours inside P10 to P90 (goal: 80%); how many stressed hours had
   a warning (P90 above the threshold), and how many warnings were right.
6. **Trading, on paper only**, with the settings already in `configs/backtest.yaml`, at HB_WEST:
   - a 50 MW wind farm that sells 50% less day-ahead in hours with a warning;
   - the same farm selling 50% less day-ahead when our P50 is more than 5,000 MW above ERCOT's forecast,
     and 50% more when it is more than 5,000 MW below;
   - a 50 MW, 2-hour battery that trades in real time, in hours picked from the 50/50 average, on days when
     our highest P50 is above ERCOT's highest hour, and otherwise follows day-ahead prices.

   Each is compared with the usual plan. The farm rules are also compared with selling 50% more in every hour.

Known weakness at the start: the model was too high on each Christmas Day from 2022 to 2025.

"""The report's live test section: how the forecasts saved in advance did.

Reads the tables saved by live/score.py. Before the first scored day it only says when the test
starts. All sentences are chosen by the numbers, so they stay true as days are added.
"""

import pandas as pd

from grid_stress.config import BacktestConfig, LiveConfig, LiveScoring
from grid_stress.live.score import accuracy, trading
from grid_stress.report.pieces import chart_html, dollars, event_chart, percent

FORECASTS = {
    "p50": "Our forecast (P50)",
    "ercot": "ERCOT's own forecast",
    "blend": "50/50 average of the two",
}
TRADES = {
    "farm_warnings": "Wind farm: sell less on our warnings",
    "farm_disagreement": "Wind farm: act when we disagree with ERCOT",
    "farm_always_more": "Wind farm: always sell more (no forecast)",
    "battery": "Battery: real time when our peak is above ERCOT's",
}


def error_table(scores: dict[str, float]) -> str:
    rows = []
    for name, label in FORECASTS.items():
        stressed = f"{scores[f'mae_stressed_{name}']:,.0f}" if scores["stressed_hours"] else "–"
        rows.append(
            f"<tr><td>{label}</td><td>{scores[f'mae_{name}']:,.0f}</td><td>{stressed}</td></tr>"
        )
    header = (
        "<tr><th>Average error in MW (lower is better)</th>"
        "<th>All hours</th><th>Stressed hours</th></tr>"
    )
    return f'<div class="scroll narrow"><table>{header}{"".join(rows)}</table></div>'


def trade_table(values: dict[str, float]) -> str:
    rows = [
        f"<tr><td>{label}</td><td>{dollars(values[name])}</td></tr>"
        for name, label in TRADES.items()
    ]
    header = "<tr><th>Trading on paper</th><th>Compared with the usual plan</th></tr>"
    return f'<div class="scroll narrow"><table>{header}{"".join(rows)}</table></div>'


def warning_sentence(scores: dict[str, float]) -> str:
    """No percentages when there is nothing to divide by."""
    if scores["stressed_hours"]:
        first = (
            f"{percent(scores['recall'])} of the {scores['stressed_hours']} stressed hours "
            "had a warning."
        )
    else:
        first = "No hour was stressed."
    if scores["warned_hours"]:
        right = percent(scores["precision"])
        return (
            f"{first} {right} of the {scores['warned_hours']} hours with a warning were stressed."
        )
    return f"{first} We gave no warnings."


def day_sentence(days: pd.Series, scoring: LiveScoring) -> str:
    """How many days were scored, and every day that could not be."""
    scored = int((days == "scored").sum())
    text = f"<b>Days scored: {scored}</b>, starting on {scoring.first_day:%d %B %Y}."
    if scored < scoring.enough_days:
        text += f" That is too few to judge: we wait for at least {scoring.enough_days}."
    failed = days[~days.isin(["scored", "waiting for data"])]
    if failed.empty:
        return text + " No day was missed."
    listed = ", ".join(f"{day:%d %b %Y} ({status})" for day, status in failed.items())
    return f"{text} Not counted: {listed}."


def newest_days(hours: pd.DataFrame, count: int) -> pd.DataFrame:
    """Empty rows are added for missing hours, so the chart shows a gap and not a line."""
    issue_times = hours["issue_time"].drop_duplicates().nlargest(count)
    newest = hours[hours["issue_time"].isin(issue_times)].set_index("valid_time")
    return newest.asfreq("h").reset_index()


def scored_text(
    days: pd.Series, hours: pd.DataFrame, live: LiveConfig, settings: BacktestConfig, timezone: str
) -> str:
    scores, values = accuracy(hours), trading(hours, settings, live.scoring)
    chart = event_chart(newest_days(hours, live.scoring.chart_days), timezone)
    return f"""<p>{day_sentence(days, live.scoring)}</p>
{error_table(scores)}
<p>Our P10–P90 band held {percent(scores["coverage"])} of hours (goal: 80%).
{warning_sentence(scores)}</p>
<h3>The newest scored days</h3>
{chart_html(chart)}
{trade_table(values)}"""


def live_section(live: LiveConfig, settings: BacktestConfig, timezone: str) -> str:
    folder, scoring = live.files.scores, live.scoring
    intro = (
        "The backtest above looks back. In this test every forecast is saved publicly before "
        "its day begins, under rules written before the first day "
        f'(<a href="{scoring.log_url}">see the log</a>).'
    )
    if (folder / "hours.parquet").exists():
        days = pd.read_csv(folder / "days.csv", index_col="day", parse_dates=["day"])["status"]
        hours = pd.read_parquet(folder / "hours.parquet")
        body = scored_text(days, hours, live, settings, timezone)
    else:
        start = f"{scoring.first_day:%d %B %Y}"
        body = f"<p>The first day that counts is {start}. No day is scored yet.</p>"
    return f"<h2>The live test</h2>\n<p>{intro}</p>\n{body}"

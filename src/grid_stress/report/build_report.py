"""Build the one-page backtest report: a single HTML file that opens without a server.

Report step, the last of the pipeline. Reads the tables saved by backtest/run.py, draws the
charts with Plotly and fills report/template.html. Every number on the page is computed
here, but the conclusions in the template are written by hand: re-read them after any change.

Usage:
    uv run python -m grid_stress.report.build_report
"""

from pathlib import Path
from string import Template

import pandas as pd
import plotly.graph_objects as go
from plotly.offline import get_plotlyjs

from grid_stress.config import (
    load_backtest_config,
    load_data_config,
    load_events_config,
    load_live_config,
)
from grid_stress.models.evaluate import coverage, mae, warning_scores
from grid_stress.report.live_section import live_section
from grid_stress.report.pieces import (
    chart_html,
    count_of,
    dollars,
    event_chart,
    gw,
    percent,
    value_chart,
)

TEMPLATE = Path(__file__).with_name("template.html")


# ---------- page sections ----------


def event_section(name: str, note: str, chart: go.Figure, facts: str, reasons: list[str]) -> str:
    items = "".join(f"<li>{reason}</li>" for reason in reasons)
    why = f"<h3>Why the forecast was high at the peak hour</h3><ul>{items}</ul>" if items else ""
    return (
        f'<section class="event" data-name="{name}"><p>{note} {facts}</p>'
        f"{chart_html(chart)}{why}</section>"
    )


def peak_size(row: pd.Series, timezone: str) -> str:
    """How high the event's highest hour was, compared with our band."""
    start = row["peak_time"].tz_convert(timezone) - pd.Timedelta(hours=1)
    inside = "above" if row["peak_net_load_mw"] > row["peak_p90"] else "within"
    return (
        f"The peak hour ({start:%d %b, %H:%M}) reached {gw(row['peak_net_load_mw'])} GW, "
        f"{inside} our band (P90 {gw(row['peak_p90'])} GW)."
    )


def peak_facts(row: pd.Series, timezone: str) -> str:
    """The same, and whether we warned."""
    warned = "gave a stress warning" if row["peak_warned"] else "gave no stress warning"
    ahead = f"{row['lead_h']:.0f} hours ahead"
    return f"{peak_size(row, timezone)} The forecast {warned} for it {ahead}."


def driver_sentences(drivers: pd.DataFrame, count: int = 3) -> list[str]:
    return [f"{r.reason}: <b>{r.mw / 1000:+.1f} GW</b>" for r in drivers.head(count).itertuples()]


def event_table(events: pd.DataFrame) -> str:
    rows = []
    for row in events.itertuples():
        cells = [
            f"{row.event}{'' if row.named else ' *'}",
            f"{row.start:%d %b %Y}",
            gw(row.peak_net_load_mw),
            gw(row.peak_p50),
            gw(row.peak_p90),
            gw(row.peak_ercot),
            f"{row.warned_stressed_hours} of {row.stressed_hours}" if row.stressed_hours else "–",
            f"${row.max_rt_price:,.0f}",
            dollars(row.value_ours),
        ]
        rows.append("<tr>" + "".join(f"<td>{cell}</td>" for cell in cells) + "</tr>")
    return "".join(rows)


def accuracy_table(hours: pd.DataFrame) -> str:
    stressed = hours["net_load_mw"] > hours["stress_threshold_mw"]
    names = {
        "p50": "Our forecast (P50)",
        "ercot": "ERCOT's own forecast",
        "blend": "50/50 average of the two",
        "persistence": "Same hour, last known day",
    }
    rows = [
        f"<tr><td>{label}</td><td>{mae(hours['net_load_mw'], hours[name]):,.0f}</td>"
        f"<td>{mae(hours.loc[stressed, 'net_load_mw'], hours.loc[stressed, name]):,.0f}</td></tr>"
        for name, label in names.items()
    ]
    return "".join(rows)


def headline_numbers(hours: pd.DataFrame, events: pd.DataFrame) -> dict[str, str]:
    """Every number used in the text of the template."""
    threshold = hours["stress_threshold_mw"]
    stressed = hours["net_load_mw"] > threshold
    warned = hours["warned_ours"]
    ours = warning_scores(stressed, warned)
    ercot = warning_scores(stressed, hours["warned_ercot"])
    blend_gain = 1 - mae(hours["net_load_mw"], hours["blend"]) / mae(
        hours["net_load_mw"], hours["ercot"]
    )
    named = events[events["named"]]
    years = len(hours) / 8766
    value = hours["value_ours"].sum()
    band = {
        name: coverage(rows["net_load_mw"], rows["p10"], rows["p90"])
        for name, rows in (("all", hours), ("stressed", hours[stressed]))
    }
    spread = hours["rt_price"] - hours["da_price"]
    return {
        "recall": percent(ours["recall"]),
        "precision": percent(ours["precision"]),
        "recall_ercot": percent(ercot["recall"]),
        "precision_ercot": percent(ercot["precision"]),
        "blend_gain": percent(blend_gain),
        "coverage": percent(band["all"]),
        "coverage_stressed": percent(band["stressed"]),
        "named_warned": count_of(named["peak_warned"]),
        "named_in_band": count_of(
            named["peak_net_load_mw"].between(named["peak_p10"], named["peak_p90"])
        ),
        "named_closer": count_of(
            (named["peak_p50"] - named["peak_net_load_mw"]).abs()
            < (named["peak_ercot"] - named["peak_net_load_mw"]).abs()
        ),
        "value_total": dollars(value),
        "value_year": dollars(value / years),
        "value_share": f"{100 * abs(value) / hours['usual_revenue'].sum():.1f}%",
        "value_ercot": dollars(hours["value_ercot"].sum()),
        "value_perfect": dollars(hours["value_perfect"].sum()),
        "cheaper_share": percent((spread[warned] <= 0).mean()),
        "spread": f"${abs(spread[warned].mean()):.0f}",
        "first_day": f"{hours['valid_time'].min():%B %Y}",
        "last_day": f"{hours['issue_time'].max():%B %Y}",
        "days": f"{hours['issue_time'].nunique():,}",
    }


def second_rule_numbers(result: pd.DataFrame) -> dict[str, str]:
    """Numbers for the text about the disagreement rule (backtest/disagreement.py)."""
    chosen, tested = result.loc["chosen_on"], result.loc["tested_on"]
    return {
        "rule_gap": f"{tested['threshold_mw'] / 1000:.0f} GW",
        "rule_early": dollars(chosen["value"]),
        "rule_late": dollars(tested["value"]),
        "rule_low": dollars(tested["low"]),
        "rule_high": dollars(tested["high"]),
        "rule_less": dollars(tested["value_less"]),
        "rule_more": dollars(tested["value_more"]),
        "rule_two_days": dollars(tested["best_two_days"]),
        "always_more": dollars(tested["always_more"]),
    }


PLAN_NAMES = {
    "usual: day-ahead": "Usual plan: hours and sales at day-ahead prices",
    "day-ahead hours, real-time prices": "Same hours, sold in real time",
    "ERCOT forecast, every day": "Hours from ERCOT's forecast, real time",
    "ERCOT forecast, stress warning": "Hours from ERCOT's forecast on its stress warnings",
    "perfect": "Real-time prices known in advance (impossible)",
}


def battery_table(plans: pd.DataFrame) -> str:
    """Revenue in the test period: our chosen version next to the plans without our forecast."""
    shown = plans[~plans["is_ours"] | plans["is_best"]].sort_values("tested_on", ascending=False)
    rows = []
    for plan in shown.itertuples():
        label = "<b>Our chosen plan</b>" if plan.is_ours else PLAN_NAMES[plan.plan]
        rows.append(f"<tr><td>{label}</td><td>${plan.tested_on / 1000:,.0f},000</td></tr>")
    return "".join(rows)


def battery_numbers(result: pd.Series) -> dict[str, str]:
    """Numbers for the text about the battery (backtest/battery.py)."""
    return {
        "battery_extra": dollars(result["over_usual"]),
        "battery_low": dollars(result["usual_low"]),
        "battery_high": dollars(result["usual_high"]),
        "auction_blend": f"${result['auction_blend'] / 1e6:.2f} million",
        "auction_ercot": f"${result['auction_ercot'] / 1e6:.2f} million",
    }


def main() -> None:
    config, settings = load_data_config(), load_backtest_config()
    timezone = config.ercot.timezone
    folder = config.paths.reports / "backtest"
    hours, early, events, drivers = (
        pd.read_parquet(folder / f"{name}.parquet")
        for name in ("hours", "early_hours", "events", "drivers")
    )
    notes = {event.name: event.note for event in load_events_config().events}
    local_day = (hours["valid_time"] - pd.Timedelta(hours=1)).dt.tz_convert(timezone).dt.date

    sections = []
    for _, row in events[events["named"]].iterrows():
        chart = event_chart(
            hours[(local_day >= row["start"]) & (local_day <= row["end"])], timezone
        )
        reasons = driver_sentences(drivers[drivers["event"] == row["event"]])
        note = notes[row["event"]]
        sections.append(
            event_section(row["event"], note, chart, peak_facts(row, timezone), reasons)
        )
    for name in (event.name for event in load_events_config().events if event.load_shed):
        facts = (
            "The model had only six weeks of earlier data, so this forecast is shown but not "
            "scored, and no value is claimed."
        )
        sections.append(event_section(name, notes[name], event_chart(early, timezone), facts, []))

    year = (hours["valid_time"] - pd.Timedelta(hours=1)).dt.tz_convert(timezone).dt.year
    page = Template(TEMPLATE.read_text()).substitute(
        headline_numbers(hours, events)
        | second_rule_numbers(pd.read_parquet(folder / "disagreement_result.parquet"))
        | battery_numbers(pd.read_parquet(folder / "battery_result.parquet").iloc[0]),
        battery_table=battery_table(pd.read_parquet(folder / "battery_plans.parquet")),
        battery_mw=f"{settings.battery.power_mw:.0f}",
        battery_hours=settings.battery.duration_h,
        battery_efficiency=percent(settings.battery.efficiency),
        plotly_js=get_plotlyjs(),
        live=live_section(load_live_config(), settings, timezone),
        events="".join(sections),
        event_table=event_table(events),
        accuracy_table=accuracy_table(hours),
        value_chart=chart_html(value_chart(hours.groupby(year)[["value_ours"]].sum())),
        capacity=f"{settings.farm.capacity_mw:.0f}",
        capacity_factor=percent(settings.farm.capacity_factor),
        hold_back=percent(settings.farm.hold_back_share),
        rule_share=percent(settings.disagreement.change_share),
        rule_start=f"{settings.holdout.test_start:%B %Y}",
        hub=config.ercot.price_hub,
    )
    out_path = config.paths.reports / "backtest_report.html"
    out_path.write_text(page)
    print(f"report: {out_path}")


if __name__ == "__main__":
    main()

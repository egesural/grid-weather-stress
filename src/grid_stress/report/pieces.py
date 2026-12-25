"""Small building blocks of the report page: number formats and charts.

Used by build_report.py (the backtest) and live_section.py (the live test).
"""

import pandas as pd
import plotly.graph_objects as go

INK, MUTED, GRID = "#191919", "#666666", "#e4e4e4"
BLUE, ORANGE, BAND = "#257de0", "#f47230", "rgba(37, 125, 224, 0.18)"


# ---------- small text helpers ----------


def gw(mw: float) -> str:
    return f"{mw / 1000:.1f}"


def dollars(value: float) -> str:
    """-421428 -> '−$421,000' (rounded to thousands: the inputs are not more exact)."""
    sign = "−" if value < 0 else "+"
    return f"{sign}${abs(value) / 1000:,.0f},000" if abs(value) >= 500 else "$0"


def percent(share: float) -> str:
    return f"{100 * share:.0f}%"


def count_of(flags: pd.Series) -> str:
    """'all 10' or '7 of the 10'."""
    return f"all {len(flags)}" if flags.all() else f"{int(flags.sum())} of the {len(flags)}"


# ---------- charts ----------


def style(figure: go.Figure, y_title: str, height: int) -> go.Figure:
    figure.update_layout(
        height=height,
        margin={"l": 56, "r": 16, "t": 12, "b": 36},
        paper_bgcolor="white",
        plot_bgcolor="white",
        font={"family": "system-ui, sans-serif", "size": 13, "color": INK},
        legend={"orientation": "h", "y": -0.2, "yanchor": "top", "x": 0},
        hovermode="x unified",
    )
    figure.update_xaxes(showgrid=False, linecolor=GRID)
    figure.update_yaxes(title=y_title, gridcolor=GRID, zerolinecolor=MUTED)
    return figure


def event_chart(hours: pd.DataFrame, timezone: str) -> go.Figure:
    """Measured net load against our band and ERCOT's forecast, in local time."""
    hours = hours.sort_values("valid_time")
    time = hours["valid_time"].dt.tz_convert(timezone).dt.tz_localize(None)
    in_gw = hours[["net_load_mw", "p10", "p50", "p90", "ercot", "stress_threshold_mw"]] / 1000
    # Plotly cannot fill a band with holes: over missing hours it gets zero width instead.
    middle = in_gw["p50"].interpolate()
    band = in_gw[["p10", "p90"]].apply(lambda edge: edge.fillna(middle))
    hover = "%{y:.1f} GW"
    figure = go.Figure()
    figure.add_scatter(
        x=time, y=band["p90"], name="P90", line={"width": 0}, showlegend=False, hovertemplate=hover
    )
    figure.add_scatter(
        x=time,
        y=band["p10"],
        name="P10",
        line={"width": 0},
        fill="tonexty",
        fillcolor=BAND,
        showlegend=False,
        hovertemplate=hover,
    )
    # An empty trace, only to give the band its own legend entry.
    figure.add_scatter(
        x=[None], y=[None], name="Our P10–P90 band", mode="markers",
        marker={"color": BAND, "size": 14, "symbol": "square"},
    )  # fmt: skip
    lines = [
        ("p50", "Our forecast (P50)", {"color": BLUE, "width": 2}),
        ("ercot", "ERCOT forecast", {"color": ORANGE, "width": 2, "dash": "dash"}),
        ("net_load_mw", "Measured", {"color": INK, "width": 2}),
        ("stress_threshold_mw", "Stress threshold", {"color": MUTED, "width": 1, "dash": "dot"}),
    ]
    for column, name, line in lines:
        figure.add_scatter(x=time, y=in_gw[column], name=name, line=line, hovertemplate=hover)
    return style(figure, "Net load (GW)", 380)


def value_chart(by_year: pd.DataFrame) -> go.Figure:
    figure = go.Figure(
        go.Bar(
            x=[str(year) for year in by_year.index],
            y=by_year["value_ours"] / 1000,
            marker={"color": BLUE, "cornerradius": 4},
            width=0.45,
            text=[dollars(value) for value in by_year["value_ours"]],
            textposition="outside",
            cliponaxis=False,
            hovertemplate="%{x}: %{text}<extra></extra>",
        )
    )
    style(figure, "Extra revenue (thousand $)", 280).update_layout(hovermode="closest")
    lowest = by_year["value_ours"].min() / 1000
    figure.update_yaxes(range=[min(lowest, 0) * 1.2, max(by_year["value_ours"].max() / 1000, 30)])
    return figure


def chart_html(figure: go.Figure) -> str:
    config = {"displayModeBar": False, "responsive": True}
    return figure.to_html(full_html=False, include_plotlyjs=False, config=config)

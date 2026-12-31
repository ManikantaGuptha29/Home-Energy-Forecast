"""Interactive charts for the Streamlit app. Inputs always use Wh."""

import plotly.graph_objects as go

INK = "#172F49"
TEAL = "#00796C"
AMBER = "#C0641F"


def format_chart(fig, ylabel, *, ticks="%H:%M"):
    fig.update_layout(
        template="plotly_white",
        plot_bgcolor="#FFFFFF",
        paper_bgcolor="#FFFFFF",
        height=310,
        margin=dict(l=12, r=16, b=12, t=14),
        font=dict(family="Arial, sans-serif", size=13, color=INK),
        legend=dict(orientation="h", x=0, y=1.04, yanchor="bottom"),
        hovermode="x unified",
        hoverlabel=dict(bgcolor="white", font_size=13),
        xaxis=dict(showgrid=False, tickformat=ticks, hoverformat="%d %b %H:%M", nticks=9,
                   ticklabelstandoff=6),
        yaxis=dict(title=ylabel, gridcolor="#E3EBEF", zeroline=False, rangemode="tozero"),
    )
    return fig


def day_chart(day, origin):
    fig = go.Figure()
    for column, name, color, dash in [
        ("actual_wh", "Actual", INK, "solid"),
        ("baseline_wh", "Last hour", AMBER, "dash"),
        ("model_wh", "Model", TEAL, "solid"),
    ]:
        fig.add_scatter(
            x=day.index, y=day[column], name=name, mode="lines",
            line=dict(color=color, width=2.5, dash=dash),
            hovertemplate="%{y:,.1f} Wh<extra></extra>",
        )
        fig.add_scatter(
            x=[origin], y=[day.loc[origin, column]], mode="markers", showlegend=False,
            marker=dict(size=10, color=color, line=dict(color="white", width=2)),
            hoverinfo="skip",
        )
    fig.add_vline(x=origin, line_width=1.5, line_dash="dot", line_color="#6A8090")
    return format_chart(fig, "Next-hour energy (Wh)")


def meter_chart(meter):
    fig = go.Figure(go.Scatter(
        x=meter.index, y=meter, line=dict(color=TEAL, width=2),
        fill="tozeroy", fillcolor="rgba(0,121,108,.09)", name="Appliances",
        hovertemplate="%{y:,.0f} Wh<extra></extra>",
    ))
    return format_chart(fig, "Energy per 10 minutes (Wh)")


def daily_chart(meter):
    daily = meter.resample("D").sum(min_count=144).dropna() / 1000
    fig = go.Figure(go.Bar(
        x=daily.index, y=daily, marker_color=TEAL,
        hovertemplate="%{x|%d %b} · %{y:,.2f} kWh<extra></extra>",
    ))
    fig = format_chart(fig, "Daily total (kWh)", ticks="%d %b")
    fig.update_layout(hovermode="closest")
    return fig


def error_chart(predictions):
    daily = predictions[["baseline_abs_error_wh", "model_abs_error_wh"]].resample("D").mean()
    fig = go.Figure()
    for column, name, color in [
        ("baseline_abs_error_wh", "Last hour", AMBER),
        ("model_abs_error_wh", "Model", TEAL),
    ]:
        fig.add_bar(x=daily.index, y=daily[column], name=name, marker_color=color,
                    hovertemplate="%{y:,.1f} Wh<extra></extra>")
    return format_chart(fig, "Mean absolute error (Wh)", ticks="%d %b")

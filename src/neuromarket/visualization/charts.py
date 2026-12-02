"""Altair charts for the saved research tables."""
import altair as alt


DECK_RANGE = ["#185680", "#9A3F23", "#00766C", "#6C4B96"]
TEAL = "#075E57"
INK = "#142E31"
GRID = "#D5E4E0"


def style(chart):
    return (chart.configure_view(stroke=None)
            .configure_axis(gridColor=GRID, domainColor=GRID, labelColor=INK, titleColor=INK)
            .configure_legend(labelColor=INK, titleColor=INK))


def interval(table, *, row, point, low, high, axis, zero=False):
    order = table.sort_values(point)[row].tolist()
    y = alt.Y(f"{row}:N", title=None, sort=order, axis=alt.Axis(labelLimit=220))
    scale = alt.Scale(zero=False)
    base = alt.Chart(table)
    rules = base.mark_rule(color=TEAL, strokeWidth=2).encode(y=y, x=alt.X(f"{low}:Q", title=axis, scale=scale),
                                                               x2=f"{high}:Q")
    dots = base.mark_point(filled=True, size=70, color=TEAL).encode(
        y=y, x=alt.X(f"{point}:Q", title=axis, scale=scale),
        tooltip=[alt.Tooltip(f"{row}:N"), *[alt.Tooltip(f"{x}:Q", format=".4f") for x in (point, low, high)]])
    chart = rules + dots
    if zero:
        chart = alt.Chart().mark_rule(color="#9A3F23", strokeDash=[4, 4]).encode(x=alt.datum(0)) + chart
    return style(chart.properties(height=max(120, 33 * len(order))))


def lines(table, x, y, series, x_title, y_title, *, decks=False, y_limit=None):
    color = alt.Color(f"{series}:N", title=series.capitalize(), legend=alt.Legend(orient="bottom"))
    if decks:
        color = color.scale(domain=["A", "B", "C", "D"], range=DECK_RANGE)
    return style(alt.Chart(table).mark_line(point=len(table) < 80).encode(
        x=alt.X(f"{x}:Q", title=x_title, axis=alt.Axis(tickMinStep=1)),
        y=alt.Y(f"{y}:Q", title=y_title, scale=alt.Scale(domain=y_limit if y_limit is not None else alt.Undefined, zero=False)),
        color=color,
        tooltip=[f"{series}:N", f"{x}:Q", alt.Tooltip(f"{y}:Q", format=".3f")],
    ).properties(height=245))


def deck_curves(table):
    return style(alt.Chart(table).mark_line(point=True).encode(
        x=alt.X("block:Q", title="Block of 20 trials", axis=alt.Axis(tickMinStep=1)),
        y=alt.Y("share:Q", title="Choice share", scale=alt.Scale(domain=[0, 1])),
        color=alt.Color("deck:N", title="Deck", scale=alt.Scale(domain=["A", "B", "C", "D"], range=DECK_RANGE),
                        legend=alt.Legend(orient="bottom")),
        strokeDash=alt.StrokeDash("source:N", title=None, legend=alt.Legend(orient="bottom")),
        tooltip=["deck:N", "source:N", "block:Q", alt.Tooltip("share:Q", format=".1%")],
    ).properties(height=245))


def reliability(table, deck):
    line = alt.Chart().mark_line(color="#69817C", strokeDash=[4, 4]).encode(
        x="predicted:Q", y="observed:Q").properties(data={"values": [
            {"predicted": 0, "observed": 0}, {"predicted": 1, "observed": 1}]})
    points = alt.Chart(table).mark_circle(color=DECK_RANGE["ABCD".index(deck)], opacity=0.85).encode(
        x=alt.X("predicted:Q", title="Mean predicted probability", scale=alt.Scale(domain=[0, 1])),
        y=alt.Y("observed:Q", title="Observed frequency", scale=alt.Scale(domain=[0, 1])),
        size=alt.Size("n:Q", title="Predictions", scale=alt.Scale(range=[20, 200])),
        tooltip=["bin:O", "n:Q", alt.Tooltip("predicted:Q", format=".3f"), alt.Tooltip("observed:Q", format=".3f")],
    )
    return style((line + points).properties(height=245))

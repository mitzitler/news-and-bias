"""Streamlit dashboard: which US disasters got news coverage, and which didn't.

Reads only from the Postgres serving tables. Run with `make dashboard`.
"""

import math
from datetime import UTC, date, datetime, timedelta

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import psycopg
import streamlit as st

from news_and_bias.config import FOLLOWUP_DAYS
from news_and_bias.serving import dashboard_data as dd
from news_and_bias.serving import postgres

SETUP_HINT = (
    "To try it with sample data: `make up && make seed-dashboard`. "
    "For real data, load a batch run with `make load-batch`."
)
SOURCE = "Source: GDELT Global Knowledge Graph; NOAA Storm Events Database."
METRICS = {
    "Coverage gap": "coverage_index",
    "Articles": "articles",
    "Share of the state's news": "share",
}

# Editorial palette: near-black ink, warm grays, orange for "less", purple for "more", teal for
# single-series charts. No red or blue, which read as US political parties on a state map.
INK = "#121212"
SECONDARY = "#52514e"
MUTED = "#898781"
RULE = "#e1e0d9"
NEUTRAL = "#f0efec"
NO_DATA = "#ffffff"
NO_HARM = "#dcdad3"
UNOBSERVED = "#a9a69d"
LESS = "#eb6834"
MORE = "#6250d6"
ACCENT = "#0f9a7e"
SANS = "Libre Franklin, Helvetica Neue, Arial, sans-serif"
# Diverging on log10(coverage index): 10x less (orange) through typical (gray) to 10x more (purple).
GAP_SCALE = [
    (0.0, "#a8461a"),
    (0.25, LESS),
    (0.42, "#f6b89c"),
    (0.5, NEUTRAL),
    (0.58, "#c3bdf2"),
    (0.75, MORE),
    (1.0, "#3b2c99"),
]
ACCENT_SCALE = ["#e3f4ef", "#a5dccd", "#55bba0", "#0f9a7e", "#0a5f4e"]
# Zoom and pan from the chart toolbar; scroll zoom stays off so it never hijacks page scrolling.
CHART_CONFIG = {
    "scrollZoom": False,
    "displaylogo": False,
    "modeBarButtonsToRemove": ["lasso2d", "select2d"],
}
GAP_TICKS = {-1: "10× less", -0.5: "3× less", 0: "Typical", 0.5: "3× more", 1: "10× more"}

st.set_page_config(page_title="News and Bias", layout="wide", initial_sidebar_state="collapsed")
st.markdown(
    f"""
    <style>
    @import url("https://fonts.googleapis.com/css2?family=Source+Serif+4:opsz,wght@8..60,400..700&display=swap");
    h1, h2, h3 {{ font-family: "Source Serif 4", Georgia, "Times New Roman", serif !important; }}
    .block-container {{ max-width: 1080px; padding-top: 2.5rem; }}
    h1 {{ font-size: 2.6rem !important; font-weight: 700 !important; letter-spacing: -0.01em; }}
    h3 {{ font-weight: 700 !important; }}
    .dek {{ color: {SECONDARY}; font-size: 1.05rem; line-height: 1.5; max-width: 46rem;
            margin: -0.4rem 0 0.8rem; }}
    .source {{ color: {MUTED}; font-size: 0.78rem; border-top: 1px solid {RULE};
               padding-top: 0.4rem; margin-top: 0.2rem; }}
    .glossary dt {{ font-weight: 700; margin-top: 1rem; }}
    .glossary dd {{ margin: 0.2rem 0 0 0; color: {SECONDARY}; max-width: 46rem; }}
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_data(ttl=600)
def load_bounds() -> tuple[date, date] | None:
    with postgres.connect_postgres() as connection:
        return postgres.read_historical_bounds(connection)


@st.cache_data(ttl=600)
def load_daily(start: date, end: date) -> list[dict]:
    with postgres.connect_postgres() as connection:
        return postgres.read_historical_daily(connection, start, end)


@st.cache_data(ttl=600)
def load_baseline(start: date, end: date) -> list[dict]:
    with postgres.connect_postgres() as connection:
        return postgres.read_historical_baseline(connection, start, end)


@st.cache_data(ttl=600)
def load_source() -> str | None:
    with postgres.connect_postgres() as connection:
        return postgres.read_metadata(connection, "historical_source")


@st.cache_data(ttl=600)
def load_followup(start: date, end: date) -> list[dict]:
    with postgres.connect_postgres() as connection:
        return postgres.read_historical_followup(connection, start, end)


@st.cache_data(ttl=30)
def load_live(start: date, end: date) -> list[dict]:
    with postgres.connect_postgres() as connection:
        return postgres.read_live_coverage(connection, start, end)


@st.cache_data(ttl=30)
def load_scores(start: date, end: date) -> list[dict]:
    with postgres.connect_postgres() as connection:
        return postgres.read_coverage_scores(connection, start, end)


def hazard_label(hazard: str) -> str:
    if hazard == "unmapped_gdelt":
        return "other (GDELT tag with no NOAA match)"
    return hazard.replace("_", " ")


def gap_phrase(
    index: float,
    impact: float = 0,
    missing_days: int = 0,
    unscored_days: int = 0,
    partial_days: int = 0,
) -> str:
    if pd.isna(index) and impact <= 0:
        return "no NOAA impact"
    if pd.isna(index) and partial_days:
        return f"incomplete news for {partial_days:.0f} day{'s' if partial_days > 1 else ''}"
    if pd.isna(index) and unscored_days:
        return (
            f"confidence unavailable for {unscored_days:.0f} day{'s' if unscored_days > 1 else ''}"
        )
    if pd.isna(index) and missing_days:
        return f"no news data for {missing_days:.0f} day{'s' if missing_days > 1 else ''}"
    if pd.isna(index):
        return "gap not computable" if impact > 0 else "no NOAA impact"
    if index == 0:
        return "no coverage at all"
    if 0.9 <= index <= 1.1:
        return "about typical coverage"
    if index < 1:
        return f"{1 / index:.1f}× less coverage than typical"
    return f"{index:.1f}× more coverage than typical"


def money(value: float) -> str:
    if value >= 1e9:
        return f"${value / 1e9:.1f} billion"
    if value >= 1e6:
        return f"${value / 1e6:.0f} million"
    return f"${value:,.0f}"


def headline(title: str, dek: str | None = None) -> None:
    st.markdown(f"### {title}")
    if dek:
        st.markdown(f'<p class="dek">{dek}</p>', unsafe_allow_html=True)


def source(note: str = "") -> None:
    st.markdown(f'<p class="source">{SOURCE} {note}</p>', unsafe_allow_html=True)


def style(figure: go.Figure, height: int) -> go.Figure:
    """Quiet chrome: no frame, dotted horizontal rules only, gray type, white hover cards."""
    figure.update_layout(
        template="simple_white",
        height=height,
        font={"family": SANS, "size": 13, "color": SECONDARY},
        paper_bgcolor="white",
        plot_bgcolor="white",
        margin={"l": 0, "r": 10, "t": 10, "b": 0},
        hoverlabel={
            "bgcolor": "white",
            "bordercolor": RULE,
            "font": {"family": SANS, "color": INK},
        },
        showlegend=False,
    )
    figure.update_xaxes(
        showgrid=False, zeroline=False, linecolor=RULE, ticks="", title_font_color=MUTED
    )
    figure.update_yaxes(
        showgrid=True, gridcolor=RULE, griddash="dot", zeroline=False, showline=False,
        ticks="", title_font_color=MUTED,
    )  # fmt: skip
    return figure


def date_range(picked: tuple[date, ...]) -> tuple[date, date]:
    return picked if len(picked) == 2 else (picked[0], picked[0])


def gap_phrases(frame: pd.DataFrame) -> pd.Series:
    def flags(kind: str) -> pd.Series:
        return frame.get(f"excluded_{kind}_days", frame[f"{kind}_days"])

    return pd.Series(
        [
            gap_phrase(index, impact, missing, unscored, partial)
            for index, impact, missing, unscored, partial in zip(
                frame["coverage_index"],
                frame["impact"],
                flags("missing"),
                flags("unscored"),
                flags("partial"),
                strict=True,
            )
        ],
        index=frame.index,
        dtype=object,
    )


def data_status(bounds: tuple[date, date], source_name: str | None, days: dict[str, int]) -> str:
    """One line on what is loaded: real or synthetic, which dates, how complete."""
    kind = {
        None: "Unknown source",
        "synthetic": "Synthetic sample data (made up)",
    }.get(source_name, "Real data from a batch run")
    first, last = bounds
    status = f"{days['complete']} complete days"
    if days["partial"]:
        status += f", {days['partial']} with some GKG files missing"
    if days["missing"]:
        status += f", {days['missing']} with no news data"
    return f"{kind} · {first:%b} {first.day} to {last:%b} {last.day}, {last.year} loaded · {status}"


st.title("News coverage of US disasters")
st.markdown(
    '<p class="dek">How much news coverage US natural disasters received, next to the deaths '
    "and damage NOAA recorded for each one.</p>",
    unsafe_allow_html=True,
)

try:
    bounds = load_bounds()
    if bounds is not None:
        loaded_daily = load_daily(*bounds)
        default_start = dd.first_complete_date(loaded_daily) or bounds[0]
        st.markdown(
            f'<p class="source">'
            f"{data_status(bounds, load_source(), dd.day_status(loaded_daily))}</p>",
            unsafe_allow_html=True,
        )
except (psycopg.OperationalError, KeyError) as error:
    st.error(f"Can't reach the serving database ({error}). {SETUP_HINT}")
    st.stop()

gap_tab, timeline_tab, live_tab, findings_tab, glossary_tab = st.tabs(
    ["Coverage gap", "Disaster timeline", "Live", "Findings", "Glossary"]
)

with gap_tab:
    if bounds is None:
        st.info(f"No historical data yet. {SETUP_HINT}")
    else:
        with st.expander("Filters", expanded=True):
            dates_column, hazard_column, confidence_column = st.columns(
                [2, 2, 1.4], vertical_alignment="bottom"
            )
            start, end = date_range(
                dates_column.date_input(
                    "Dates",
                    value=(default_start, bounds[1]),
                    min_value=bounds[0],
                    max_value=bounds[1],
                    format="YYYY-MM-DD",
                    key="gap_dates",
                )
            )
            if default_start > bounds[0]:
                dates_column.caption(
                    f"The initial range starts on {default_start:%b %d}, the first complete "
                    "news day. Earlier loaded dates remain selectable; incomplete periods "
                    "may have unavailable shares or coverage gaps."
                )
            daily = load_daily(start, end)
            hazard_options = dd.hazards(daily)
            hazard = (
                hazard_column.selectbox(
                    "Disaster type on the map",
                    hazard_options,
                    index=hazard_options.index("flood") if "flood" in hazard_options else 0,
                    format_func=lambda value: hazard_label(value).capitalize(),
                    key="gap_hazard",
                )
                if hazard_options
                else None
            )
            confidence_ready = dd.has_high_confidence(daily)
            high_confidence = confidence_column.toggle(
                "High-confidence articles only",
                disabled=not confidence_ready,
                help="Counts only articles whose disaster tag scored 0.6 or more."
                if confidence_ready
                else "Not available until tag-confidence scores are loaded (PR #9).",
                key="gap_confidence",
            )

        baseline_rows = load_baseline(start, end)
        table = (
            dd.state_gap_table(
                daily, hazard, high_confidence=high_confidence, baseline_rows=baseline_rows
            )
            if hazard
            else None
        )
        if table is None or table.empty:
            st.info("No coverage rows for these filters.")
        else:
            # Each onset is scored over the FOLLOWUP_DAYS after it, which can run past `end`.
            windows = load_followup(start, end + timedelta(days=FOLLOWUP_DAYS))
            gaps = dd.coverage_gaps(windows, start, end, high_confidence=high_confidence)
            # Ranking flags refer to excluded onset windows, which can extend past `end`.
            # Keep them separate from diagnostics for the selected calendar dates.
            gap_flags = ("partial_days", "missing_days", "unscored_days")
            table = table.merge(
                gaps.loc[
                    gaps["disaster_type"] == hazard,
                    ["state", "coverage_index", "incomplete_onsets", *gap_flags],
                ].rename(columns={name: f"excluded_{name}" for name in gap_flags}),
                on="state",
                how="left",
            )
            for name in ("incomplete_onsets", *(f"excluded_{name}" for name in gap_flags)):
                table[name] = table[name].fillna(0).astype(int)
            table["state_name"] = table["state"].map(dd.STATE_NAMES).fillna(table["state"])
            table["gap"] = gap_phrases(table)
            table["share_label"] = table["share"].map(
                lambda value: (
                    "share unavailable" if pd.isna(value) else f"{value:.2%} of the state's news"
                )
            )
            table["articles_label"] = table["articles"].map(
                lambda value: "articles unavailable" if pd.isna(value) else f"{value:,.0f} articles"
            )
            # A median of 0 articles per unit of harm leaves nothing to compare against.
            typical = float(gaps["typical"].iloc[0]) if not gaps.empty else float("nan")
            index_ok = typical > 0
            # Without the baseline table, the denominator only has days with some hazard row.
            share_note = (
                ""
                if baseline_rows
                else " The baseline counts only days with some disaster row, not every day."
            )

            metric_label = st.radio(
                "Color states by",
                list(METRICS),
                index=0 if index_ok else 1,
                horizontal=True,
                key="metric",
            )
            metric = METRICS[metric_label]
            period = f"{start:%b} {start.day} to {end:%b} {end.day}, {end.year}"
            if not index_ok and not gaps.empty:
                st.caption(
                    "There is no positive, observed typical coverage ratio for these dates, "
                    "so the relative gap can't be computed. Available articles and harm are shown."
                )
            untagged = gaps.attrs.get("untagged_hazards", [])
            if untagged:
                st.caption(
                    "Left out of the coverage gap: "
                    + ", ".join(hazard_label(value) for value in untagged)
                    + ". GDELT tagged no articles in their complete, comparable onset windows, "
                    "so their "
                    "zeros say nothing about the news."
                )

            # The map: one disaster type, states colored by the chosen measure.
            hazard_name = hazard_label(hazard)
            if metric == "coverage_index":
                scored = table[table["coverage_index"].notna()]
                headline(
                    f"Coverage gap by state: {hazard_name}, {period}",
                    "Each state's articles per unit of harm, compared with the typical disaster "
                    "in these dates. Orange is less coverage than typical and purple is more. "
                    "Light gray states had no recorded deaths or damage, dark gray states had "
                    "harm but no comparable count, and white states have no rows. Hover a "
                    "state for its numbers.",
                )
                map_rows = scored.assign(
                    color=scored["coverage_index"].clip(0.1, 10).map(math.log10)
                )
                color, scale, range_color = "color", GAP_SCALE, (-1, 1)
            else:
                map_rows = table[table[metric].notna()].assign(
                    color=lambda f: f[metric].astype(float)
                )
                color, scale, range_color = "color", ACCENT_SCALE, None
                headline(
                    f"{metric_label} by state: {hazard_name}, {period}",
                    (
                        "Articles counted."
                        if metric == "articles"
                        else "Disaster articles as a share of all of the state's news." + share_note
                    )
                    + " Dark gray states are missing news data; white states have no rows.",
                )

            figure = px.choropleth(
                map_rows,
                locations="state",
                locationmode="USA-states",
                scope="usa",
                color=color,
                color_continuous_scale=scale,
                range_color=range_color,
                custom_data=[
                    "state_name",
                    "gap",
                    "articles_label",
                    "deaths",
                    "damage_usd",
                    "share_label",
                ],
            )
            hover = (
                "<b>%{customdata[0]}</b><br>%{customdata[1]}<br>"
                "%{customdata[2]} · %{customdata[5]}<br>"
                "%{customdata[3]:,.0f} deaths · $%{customdata[4]:,.0f} damage<extra></extra>"
            )
            figure.update_traces(
                marker_line_color="white", marker_line_width=1, hovertemplate=hover
            )
            # States with rows but no color: no recorded harm, or news data missing.
            unscored = table[~table["state"].isin(map_rows["state"])]
            # Harm and news completeness are separate facts. Only the gap map has
            # a no-harm shade; unavailable shares/counts keep the missing-data shade.
            no_harm = (unscored["impact"] <= 0) & (metric == "coverage_index")
            for shade, rows in ((NO_HARM, unscored[no_harm]), (UNOBSERVED, unscored[~no_harm])):
                if rows.empty:
                    continue
                figure.add_trace(
                    go.Choropleth(
                        locations=rows["state"],
                        locationmode="USA-states",
                        z=[0] * len(rows),
                        colorscale=[(0, shade), (1, shade)],
                        showscale=False,
                        marker_line_color="white",
                        marker_line_width=1,
                        customdata=rows[
                            [
                                "state_name",
                                "gap",
                                "articles_label",
                                "deaths",
                                "damage_usd",
                                "share_label",
                            ]
                        ],
                        hovertemplate=hover,
                    )
                )
            colorbar = {"thickness": 10, "len": 0.6, "outlinewidth": 0, "title": ""}
            if metric == "coverage_index":
                colorbar |= {"tickvals": list(GAP_TICKS), "ticktext": list(GAP_TICKS.values())}
            elif metric == "share":
                colorbar |= {"tickformat": ".1%"}
            figure.update_layout(coloraxis_colorbar=colorbar)
            figure.update_geos(
                landcolor=NO_DATA, subunitcolor="#d4d3cc", showlakes=False, bgcolor="white"
            )
            style(figure, 460).update_layout(margin={"l": 0, "r": 0, "t": 0, "b": 0})
            st.plotly_chart(figure, width="stretch", config=CHART_CONFIG)
            if table["partial_days"].sum() or gaps["partial_days"].sum():
                st.caption(
                    "Some days have only partial GKG files. Raw article totals show what "
                    "arrived, but state shares and articles per impact are unavailable for "
                    "incomplete selected periods. The coverage-gap ranking excludes each "
                    "affected onset's entire window, both its articles and its harm. "
                    "Excluded-window day counts describe omitted onsets, not the index."
                )
            if table["missing_days"].sum():
                st.caption(
                    "Some days have no GKG files at all, so their articles are unknown. The "
                    "coverage gap leaves out onsets whose window has such a day, both their "
                    "articles and their harm; see the Missing days column below."
                )
            if table["unscored_days"].sum():
                st.caption(
                    "Some days have news data but no confidence scores. For those states, "
                    "confidence-mode shares and coverage gaps are unavailable; the article "
                    "total shows only scored days. See the Unscored days column below."
                )

            # Every disaster at once, ranked from least to most covered for its toll.
            scatter_gaps = gaps
            picked_types = sorted(gaps["disaster_type"].unique())
            unindexed = int(gaps["articles"].isna().sum())
            gaps = gaps[gaps["coverage_index"].notna()]
            if not gaps.empty:
                headline(
                    f"Coverage gap for each disaster, {period}",
                    "Each state and disaster type with a harmful onset in these dates. Articles "
                    f"are counted from each onset through the {FOLLOWUP_DAYS} days after it and "
                    f"compared with the typical ratio of {typical:.0f} articles per death or "
                    "$10 million of damage. Use the controls to narrow or reorder the list.",
                )
                types_column, order_column, count_column = st.columns(
                    [3, 1.6, 1.6], vertical_alignment="bottom"
                )
                type_options = sorted(gaps["disaster_type"].unique())
                picked_types = types_column.multiselect(
                    "Disaster types",
                    type_options,
                    default=type_options,
                    format_func=lambda value: hazard_label(value).capitalize(),
                    key="ranked_types",
                )
                order = order_column.selectbox(
                    "Order", ["Least coverage first", "Most coverage first"], key="ranked_order"
                )
                gaps = gaps[gaps["disaster_type"].isin(picked_types)]
                shown = count_column.number_input(
                    "Disasters shown",
                    min_value=1,
                    max_value=max(len(gaps), 1),
                    value=max(min(len(gaps), 20), 1),
                    key="ranked_count",
                )
                if gaps.empty:
                    st.info("Pick at least one disaster type.")
            if not gaps.empty:
                ranked = gaps.sort_values(
                    "coverage_index", ascending=order == "Least coverage first"
                ).head(shown)
                ranked = ranked.assign(
                    label=ranked["state_name"] + " " + ranked["disaster_type"].map(hazard_label),
                    gap=gap_phrases(ranked),
                )
                index = ranked["coverage_index"].clip(lower=0.05)
                colors = [LESS if value < 1 else MORE for value in index]
                figure = go.Figure()
                for label, value, line_color in zip(ranked["label"], index, colors, strict=True):
                    figure.add_trace(
                        go.Scatter(
                            x=[1, value],
                            y=[label, label],
                            mode="lines",
                            line={"color": line_color, "width": 2},
                            hoverinfo="skip",
                        )
                    )
                figure.add_trace(
                    go.Scatter(
                        x=index,
                        y=ranked["label"],
                        mode="markers",
                        marker={
                            "size": 10,
                            "color": colors,
                            "line": {"color": "white", "width": 2},
                        },
                        customdata=ranked[["gap", "articles", "deaths", "damage_usd"]],
                        hovertemplate="<b>%{y}</b><br>%{customdata[0]}<br>%{customdata[1]:,.0f} "
                        "articles · %{customdata[2]:,.0f} deaths · $%{customdata[3]:,.0f} damage"
                        "<extra></extra>",
                    )
                )
                figure.add_vline(x=1, line_color=MUTED, line_width=1)
                style(figure, 60 + 32 * len(ranked))
                figure.update_xaxes(
                    type="log",
                    tickvals=[0.1, 0.3, 1, 3, 10, 30, 100],
                    ticktext=[
                        "10× less",
                        "3× less",
                        "Typical",
                        "3× more",
                        "10× more",
                        "30× more",
                        "100× more",
                    ],
                    showgrid=True,
                    gridcolor=RULE,
                    griddash="dot",
                )
                figure.update_yaxes(autorange="reversed", showgrid=False, tickfont={"color": INK})
                figure.update_layout(margin={"l": 0, "r": 10, "t": 24, "b": 0})
                st.plotly_chart(figure, width="stretch", config=CHART_CONFIG)
                if shown < len(gaps):
                    st.caption(f"Showing {shown} of {len(gaps)} disasters.")
            if unindexed:
                st.caption(
                    f"{unindexed} disaster{'s are' if unindexed > 1 else ' is'} left out because "
                    "none of their onsets has complete news for the onset day and the "
                    f"{FOLLOWUP_DAYS} days after it (days not loaded yet, "
                    "with partial or no GKG files, "
                    "or unscored)."
                )

            # The same comparison as a scatter, with the typical ratio drawn as a line. Raw
            # counts stay visible even when the typical ratio is 0 and there is no line.
            points = scatter_gaps[
                scatter_gaps["articles"].notna() & scatter_gaps["disaster_type"].isin(picked_types)
            ]
            if not points.empty:
                headline(
                    "Articles against harm",
                    "Each dot is one state and disaster type. The dashed line is the typical "
                    "ratio of articles to harm; dots below it got less coverage than typical. "
                    "Drag to zoom, double-click to reset."
                    if index_ok
                    else "Each dot is one state and disaster type. Dots with no articles sit "
                    "on the bottom line. Drag to zoom, double-click to reset.",
                )
                label_points = st.toggle("Label every point", key="label_points")
                span = [points["impact"].min() / 1.5, points["impact"].max() * 1.5]
                points = points.assign(
                    label=points["state_name"] + " " + points["disaster_type"].map(hazard_label),
                    gap=gap_phrases(points),
                    color=[
                        MUTED if pd.isna(value) else LESS if value < 0.5 else MORE if value > 2
                        else MUTED
                        for value in points["coverage_index"]
                    ],
                    raw_articles=points["articles"].astype(float),
                    # The log axis can't show 0, so those dots sit at 1; hover shows the true 0.
                    articles=points["articles"].astype(float).clip(lower=1),
                )  # fmt: skip
                figure = go.Figure()
                if index_ok:
                    figure.add_trace(
                        go.Scatter(
                            x=span,
                            y=[value * typical for value in span],
                            mode="lines",
                            line={"color": MUTED, "width": 1, "dash": "dash"},
                            hoverinfo="skip",
                        )
                    )
                figure.add_trace(
                    go.Scatter(
                        x=points["impact"],
                        y=points["articles"],
                        mode="markers",
                        marker={
                            "size": 11,
                            "color": points["color"],
                            "line": {"color": "white", "width": 2},
                        },
                        customdata=points[["label", "gap", "deaths", "damage_usd", "raw_articles"]],
                        hovertemplate="<b>%{customdata[0]}</b><br>%{customdata[1]}<br>"
                        "%{customdata[4]:,.0f} articles · %{customdata[2]:,.0f} deaths · "
                        "$%{customdata[3]:,.0f} damage<extra></extra>",
                    )
                )
                for _, row in points.iterrows() if label_points else []:
                    figure.add_annotation(
                        x=math.log10(row["impact"]), y=math.log10(row["articles"]),
                        text=row["label"], showarrow=False, yshift=14,
                        font={"size": 12, "color": INK},
                    )  # fmt: skip
                if index_ok:
                    figure.add_annotation(
                        x=math.log10(span[1]), y=math.log10(span[1] * typical), text="Typical",
                        showarrow=False, xanchor="right", yshift=10,
                        font={"color": MUTED, "size": 12},
                    )  # fmt: skip
                style(figure, 440)
                figure.update_xaxes(
                    type="log", dtick=1, title="Harm (deaths + $10 million damage units)"
                )
                figure.update_yaxes(type="log", dtick=1, tickformat=",", title="Articles")
                st.plotly_chart(figure, width="stretch", config=CHART_CONFIG)

            source("Harm counts one death or $10 million of property and crop damage as one unit.")
            with st.expander("See the data"):
                st.dataframe(
                    table[
                        ["state_name", "articles", "share", "deaths", "damage_usd", "noaa_events",
                         "coverage_index", "partial_days", "missing_days", "unscored_days",
                         "incomplete_onsets", "excluded_partial_days", "excluded_missing_days",
                         "excluded_unscored_days"]
                    ],
                    hide_index=True,
                    width="stretch",
                    column_config={
                        "state_name": "State",
                        "articles": st.column_config.NumberColumn("Articles", format="%d"),
                        "share": st.column_config.NumberColumn("Share of news", format="percent"),
                        "deaths": st.column_config.NumberColumn("Deaths", format="%d"),
                        "damage_usd": st.column_config.NumberColumn("Damage", format="dollar"),
                        "noaa_events": st.column_config.NumberColumn("NOAA events", format="%d"),
                        "coverage_index": st.column_config.NumberColumn(
                            "Coverage vs. typical", format="%.2f×"
                        ),
                        "partial_days": st.column_config.NumberColumn(
                            "Partial days (selected dates)", format="%d"
                        ),
                        "missing_days": st.column_config.NumberColumn(
                            "Missing days (selected dates)", format="%d"
                        ),
                        "unscored_days": st.column_config.NumberColumn(
                            "Unscored days (selected dates)", format="%d"
                        ),
                        "incomplete_onsets": st.column_config.NumberColumn(
                            "Excluded onsets", format="%d"
                        ),
                        **{
                            f"excluded_{kind}_days": st.column_config.NumberColumn(
                                f"{kind.capitalize()} days in excluded windows", format="%d"
                            )
                            for kind in ("partial", "missing", "unscored")
                        },
                    },
                )  # fmt: skip

with timeline_tab:
    followup = load_followup(bounds[0], bounds[1] + timedelta(days=FOLLOWUP_DAYS)) if bounds else []
    choices = dd.onsets(followup)
    if bounds is not None:
        choices = choices[choices["event_start_date"].between(*bounds)]
    if choices.empty:
        st.info("No disaster onsets in the loaded data.")
    else:
        with st.expander("Filters", expanded=True):
            state_column, hazard_column, onset_column, options_column = st.columns(
                [1.3, 1.3, 1.1, 2.1], vertical_alignment="bottom"
            )
            state = state_column.selectbox(
                "State",
                sorted(choices["state"].unique()),
                format_func=lambda value: dd.STATE_NAMES.get(value, value),
                key="timeline_state",
            )
            choices = choices[choices["state"] == state]
            timeline_hazard = hazard_column.selectbox(
                "Disaster type",
                sorted(choices["disaster_type"].unique()),
                format_func=lambda value: hazard_label(value).capitalize(),
                key="timeline_hazard",
            )
            choices = choices[choices["disaster_type"] == timeline_hazard]
            onset = onset_column.selectbox(
                "Onset", choices["event_start_date"].tolist(), key="timeline_onset"
            )
            as_share = options_column.toggle("Share of the state's news", key="as_share")
            timeline_confidence = options_column.toggle(
                "High-confidence articles only",
                disabled=not dd.has_high_confidence(followup),
                key="timeline_confidence",
            )

        curve = dd.followup_curve(
            followup, state, timeline_hazard, onset, high_confidence=timeline_confidence
        )
        measure = "share" if as_share else "articles"
        state_name = dd.STATE_NAMES.get(state, state)
        valid = curve[curve[measure].notna()]
        if valid.empty:
            headline(f"No coverage recorded after the {state_name} {hazard_label(timeline_hazard)}")
        else:
            peak = valid.loc[valid[measure].idxmax()]
            headline(
                f"Coverage after onset: {state_name} {hazard_label(timeline_hazard)}",
                f"{'Share of the state’s news' if as_share else 'Articles'} each day after NOAA "
                f"recorded the onset on {onset:%B} {onset.day}, {onset.year}. Hover a day for "
                "its count; drag to zoom.",
            )
            figure = go.Figure(
                go.Scatter(
                    x=curve["coverage_lag_days"],
                    y=curve[measure],
                    mode="lines+markers",
                    line={"color": ACCENT, "width": 2},
                    marker={"size": 8, "color": ACCENT, "line": {"color": "white", "width": 2}},
                    fill="tozeroy",
                    fillcolor="rgba(15, 154, 126, 0.08)",
                    customdata=curve[["coverage_date"]],
                    hovertemplate="Day %{x} (%{customdata[0]|%b %d})<br>"
                    + ("%{y:.2%}" if as_share else "%{y:,.0f} articles")
                    + "<extra></extra>",
                )
            )
            figure.add_vline(x=0, line_color=MUTED, line_width=1, line_dash="dot")
            figure.add_annotation(
                x=0, y=0.02, yref="paper", text="NOAA onset", showarrow=False, xanchor="left",
                yanchor="bottom", xshift=4, font={"color": MUTED, "size": 12},
            )  # fmt: skip
            figure.add_annotation(
                x=peak["coverage_lag_days"], y=peak[measure],
                text=f"{peak[measure]:.1%}" if as_share else f"{peak[measure]:,.0f}",
                showarrow=False, yshift=16, font={"color": INK, "size": 13},
            )  # fmt: skip
            style(figure, 400)
            figure.update_xaxes(
                title="Days after onset", dtick=2, range=[-0.5, FOLLOWUP_DAYS + 0.5]
            )
            figure.update_yaxes(tickformat=".1%" if as_share else ",", rangemode="tozero")
            st.plotly_chart(figure, width="stretch", config=CHART_CONFIG)

        impact = dd.onset_impact(followup, state, timeline_hazard, onset)
        if impact:
            deaths = (
                "an unknown number of" if pd.isna(impact["deaths"]) else f"{impact['deaths']:,.0f}"
            )
            source(
                f"NOAA recorded {impact['noaa_events']:,.0f} events, {deaths} deaths and "
                f"{money(impact['damage_usd'])} in damage. Gaps are days with no coverage row."
            )


@st.fragment(run_every="60s")
def live_panel() -> None:
    today = datetime.now(UTC).date()
    latest, series = dd.latest_live(load_live(today - timedelta(days=1), today))
    if latest.empty:
        st.info(
            "No live windows in the last day. The streaming job (PR #7) writes them; "
            "`make seed-dashboard` adds sample ones."
        )
        return

    window_end = latest["window_end"].iloc[0]
    headline(
        "Latest 15-minute window",
        f"Disaster articles in the 15 minutes ending {window_end:%H:%M} UTC on "
        f"{window_end:%B} {window_end.day}. Updates every minute.",
    )
    left, right = st.columns(2, gap="large")
    top = latest.head(10).assign(
        label=lambda frame: (
            frame["state"].map(dd.STATE_NAMES).fillna(frame["state"])
            + " "
            + frame["disaster_type"].map(hazard_label)
        ),
        articles=lambda frame: frame["articles"].astype(float),
    )
    figure = go.Figure(
        go.Bar(
            x=top["articles"],
            y=top["label"],
            orientation="h",
            marker={"color": ACCENT, "cornerradius": 4},
            text=top["articles"].map("{:,.0f}".format),
            textposition="outside",
            textfont={"color": INK},
            hovertemplate="<b>%{y}</b><br>%{x:,.0f} articles<extra></extra>",
            cliponaxis=False,
        )
    )
    style(figure, 360)
    figure.update_yaxes(autorange="reversed", showgrid=False, tickfont={"color": INK})
    figure.update_xaxes(showticklabels=False)
    with left:
        st.markdown("**Top stories in the latest window**")
        st.plotly_chart(figure, width="stretch", config=CHART_CONFIG)

    figure = go.Figure(
        go.Scatter(
            x=series["window_start"],
            y=series["articles"].astype(float),
            mode="lines",
            line={"color": ACCENT, "width": 2},
            hovertemplate="%{x|%H:%M} UTC<br>%{y:,.0f} articles<extra></extra>",
        )
    )
    style(figure, 360)
    figure.update_yaxes(rangemode="tozero")
    with right:
        st.markdown("**All disaster articles, every 15 minutes**")
        st.plotly_chart(figure, width="stretch", config=CHART_CONFIG)

    headline("Model check")
    scores = dd.live_scores(load_scores(today - timedelta(days=1), today))
    if scores.empty:
        st.markdown(
            '<p class="dek">No live model scores yet. Once <code>make score-live</code> runs, '
            "this compares today's coverage with what the model predicted.</p>",
            unsafe_allow_html=True,
        )
    else:
        st.markdown(
            '<p class="dek">Today\'s articles divided by what the model predicted from each '
            "disaster's toll. Below 1 means less coverage than expected.</p>",
            unsafe_allow_html=True,
        )
        st.dataframe(
            scores.assign(state=scores["state"].map(dd.STATE_NAMES).fillna(scores["state"])),
            hide_index=True,
            width="stretch",
            column_config={
                "state": "State",
                "disaster_type": "Disaster type",
                "coverage_date": "Date",
                "predicted": st.column_config.NumberColumn("Predicted", format="%.0f"),
                "observed": st.column_config.NumberColumn("Observed", format="%d"),
                "ratio": st.column_config.NumberColumn("Observed ÷ predicted", format="%.2f"),
            },
        )
    source("Live counts come from the streaming job over GDELT's 15-minute updates.")


with live_tab:
    live_panel()

# Curated findings, written up once the real batch run is loaded. Each entry renders as a
# headline, a short paragraph and an optional note, newest first, e.g.
# {"title": "...", "body": "...", "note": "Data: Jul 2025 run, state level."}
FINDINGS: list[dict[str, str]] = []

with findings_tab:
    headline(
        "Findings",
        "What the team concluded from the real data. The other tabs are for exploring; "
        "this one is for what we found.",
    )
    if not FINDINGS:
        st.info(
            "No findings yet. They'll be added here once the full batch run is loaded "
            "(add entries to FINDINGS in dashboard/app.py)."
        )
    for finding in FINDINGS:
        headline(finding["title"], finding["body"])
        if finding.get("note"):
            source(finding["note"])

GLOSSARY = {
    "Article": "One news story in GDELT's Global Knowledge Graph (GKG), counted once per URL. "
    "An article counts toward a disaster type when GDELT tags it with a matching "
    "NATURAL_DISASTER theme and places it in the state.",
    "Baseline (the state's news)": "Every GDELT article located in the state that day, about "
    "anything. It sets the scale, so a big state's flood coverage isn't compared to a small "
    "state's on raw counts.",
    "Share of the state's news": "Disaster articles divided by the baseline: the fraction of "
    "the state's coverage that was about this disaster type.",
    "NOAA event": "A record in NOAA's Storm Events Database: a flood, tornado, heat wave and so "
    "on, with the deaths, injuries and property and crop damage NOAA attributes to it. "
    "Marine zones and territories are left out of state totals.",
    "Harm": "One death or $10 million of property and crop damage counts as one unit. $10 "
    "million is close to what US agencies use as the value of a statistical life, so neither "
    "deaths nor dollars swamp the other.",
    "Coverage gap": "A disaster's articles per unit of harm, divided by the same ratio for the "
    "typical disaster (the median) in the selected dates. Articles are counted from each onset "
    f"through the {FOLLOWUP_DAYS} days after it, so a disaster late in the range isn't cut short. "
    "1× is typical; “5× less” means a fifth of the coverage a typical disaster with the same "
    "toll got.",
    "Typical": "The median articles-per-harm ratio across every state and disaster type with "
    "a harmful onset in the selected dates. It moves when you change the dates.",
    "Onset": "The first day NOAA recorded a disaster of that type in the state. The timeline "
    f"follows coverage for {FOLLOWUP_DAYS} days after it.",
    "Partial day": "A day when some of GDELT's 96 quarter-hour files never arrived. Those days "
    "count only the articles that did arrive, so they run low.",
    "Missing day": "A day with none of GDELT's files, so its articles are unknown, not zero. "
    "An onset whose window has a missing day is left out of the coverage gap, both its articles "
    "and its harm, so an unknown count is never compared with the full toll.",
    "High-confidence articles": "Articles whose disaster tag scored 0.6 or more in the tag "
    "audit, which drops tags that are mostly noise (the audit found ICE mostly tags "
    "non-disaster stories). "
    "Available once tag-confidence scores are loaded.",
    "Live window": "A 15-minute slice of GDELT's real-time feed, counted by the streaming job "
    "as articles arrive.",
    "Observed ÷ predicted": "Today's live articles divided by what the coverage model expected "
    "for that disaster. Below 1 means the news is covering it less than its toll suggests.",
    "State vs. county": "All figures here are state totals. County rows exist in the database "
    "but are never added to them, since each state total already includes its counties.",
}

with glossary_tab:
    headline("Glossary", "What the numbers on this dashboard mean and where they come from.")
    st.markdown(
        '<dl class="glossary">'
        + "".join(f"<dt>{term}</dt><dd>{meaning}</dd>" for term, meaning in GLOSSARY.items())
        + "</dl>",
        unsafe_allow_html=True,
    )
    source(
        "GDELT GKG codebook: data.gdeltproject.org/documentation. "
        "NOAA Storm Events: ncei.noaa.gov/stormevents."
    )

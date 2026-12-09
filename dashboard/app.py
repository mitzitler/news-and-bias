"""Streamlit dashboard: which US disasters got news coverage, and which didn't.

Reads only from the Postgres serving tables. Run with `make dashboard`.
"""

from datetime import UTC, date, datetime, timedelta

import pandas as pd
import plotly.express as px
import psycopg
import streamlit as st

from news_and_bias.config import FOLLOWUP_DAYS
from news_and_bias.serving import dashboard_data as dd
from news_and_bias.serving import postgres

SETUP_HINT = (
    "To try it with sample data: `make up && make seed-dashboard`. "
    "For real data, load a batch run with `make load-batch`."
)
METRICS = {
    "Articles": "articles",
    "Share of the state's news": "share",
    "Articles per unit of NOAA impact": "articles_per_impact",
}

st.set_page_config(page_title="News and Bias", layout="wide")


@st.cache_data(ttl=600)
def load_bounds() -> tuple[date, date] | None:
    with postgres.connect_postgres() as connection:
        return postgres.read_historical_bounds(connection)


@st.cache_data(ttl=600)
def load_daily(start: date, end: date) -> list[dict]:
    with postgres.connect_postgres() as connection:
        return postgres.read_historical_daily(connection, start, end)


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
    return hazard.replace("_", " ").capitalize()


st.title("News coverage of US disasters")
st.caption(
    "GDELT news articles about each disaster type, next to the deaths and damage NOAA recorded."
)

try:
    bounds = load_bounds()
except (psycopg.OperationalError, KeyError) as error:
    st.error(f"Can't reach the serving database ({error}). {SETUP_HINT}")
    st.stop()

# Sidebar filters apply to the two historical tabs.
daily: list[dict] = []
hazard = None
high_confidence = False
start = end = None
with st.sidebar:
    st.header("Filters")
    if bounds is None:
        st.info(f"No historical data yet. {SETUP_HINT}")
    else:
        picked = st.date_input(
            "Dates", value=bounds, min_value=bounds[0], max_value=bounds[1], format="YYYY-MM-DD"
        )
        start, end = picked if len(picked) == 2 else (picked[0], picked[0])
        daily = load_daily(start, end)
        hazard_options = dd.hazards(daily)
        if hazard_options:
            hazard = st.selectbox(
                "Disaster type",
                hazard_options,
                index=hazard_options.index("flood") if "flood" in hazard_options else 0,
                format_func=hazard_label,
            )
        confidence_ready = dd.has_high_confidence(daily)
        high_confidence = st.toggle(
            "High-confidence articles only",
            disabled=not confidence_ready,
            help="Counts only articles whose disaster tag scored 0.6 or more."
            if confidence_ready
            else "Not available until tag-confidence scores are loaded (PR #9).",
        )

gap_tab, timeline_tab, live_tab = st.tabs(["Coverage gap", "Disaster timeline", "Live"])

with gap_tab:
    table = dd.state_gap_table(daily, hazard, high_confidence=high_confidence) if hazard else None
    if table is None or table.empty:
        st.info("No coverage rows for these filters.")
    else:
        metric_label = st.radio("Color states by", list(METRICS), horizontal=True)
        metric = METRICS[metric_label]
        figure = px.choropleth(
            table,
            locations="state",
            locationmode="USA-states",
            scope="usa",
            color=metric,
            color_continuous_scale="Blues",
            hover_name="state",
            hover_data={
                "state": False,
                "articles": ":,.0f",
                "share": ":.2%",
                "noaa_events": True,
                "deaths": True,
                "damage_usd": ":$,.0f",
                "partial_days": True,
            },
            labels={metric: metric_label},
        )
        figure.update_layout(margin={"l": 0, "r": 0, "t": 10, "b": 0}, height=460)
        st.plotly_chart(figure, width="stretch")
        if metric == "articles_per_impact":
            st.caption(
                "Impact counts each death and each $1M of property and crop damage as one unit. "
                "States with no NOAA impact in range are blank."
            )
        if table["partial_days"].sum():
            st.caption(
                "Some days are missing GKG files; those days count only the articles that arrived."
            )

        # Every hazard at once, so low-coverage disasters stand out against the rest.
        frames = [
            dd.state_gap_table(daily, other, high_confidence=high_confidence).assign(
                hazard=hazard_label(other)
            )
            for other in dd.hazards(daily)
        ]
        scatter = pd.concat(frames, ignore_index=True)
        scatter = scatter[(scatter["impact"] > 0) & (scatter["articles"] > 0)]
        st.subheader("Coverage against NOAA impact")
        if scatter.empty:
            st.info("No disasters with NOAA deaths or damage in this range.")
        else:
            figure = px.scatter(
                scatter.astype({"articles": float, "impact": float}),
                x="impact",
                y="articles",
                color="hazard",
                text="state",
                log_x=True,
                log_y=True,
                hover_data={"deaths": True, "damage_usd": ":$,.0f"},
                labels={
                    "impact": "NOAA impact (deaths + $1M damage units)",
                    "articles": "Articles",
                },
            )
            figure.update_traces(textposition="top center")
            figure.update_layout(height=420, margin={"t": 10})
            st.plotly_chart(figure, width="stretch")
            st.caption(
                "One dot per state and disaster type. "
                "Dots low and to the right got little coverage for their toll."
            )

        st.dataframe(
            table,
            hide_index=True,
            width="stretch",
            column_config={
                "share": st.column_config.NumberColumn("share", format="percent"),
                "damage_usd": st.column_config.NumberColumn("damage", format="dollar"),
                "articles_per_impact": st.column_config.NumberColumn(
                    "articles per impact", format="%.1f"
                ),
                "impact": st.column_config.NumberColumn("impact", format="%.1f"),
            },
        )

with timeline_tab:
    followup = load_followup(start, end + timedelta(days=FOLLOWUP_DAYS)) if bounds else []
    choices = dd.onsets(followup)
    if start is not None:
        choices = choices[choices["event_start_date"].between(start, end)]
    if choices.empty:
        st.info("No disaster onsets in this date range.")
    else:
        left, middle, right = st.columns(3)
        state = left.selectbox("State", sorted(choices["state"].unique()))
        choices = choices[choices["state"] == state]
        timeline_hazard = middle.selectbox(
            "Disaster type", sorted(choices["disaster_type"].unique()), format_func=hazard_label
        )
        choices = choices[choices["disaster_type"] == timeline_hazard]
        onset = right.selectbox("Onset", choices["event_start_date"].tolist())

        curve = dd.followup_curve(
            followup, state, timeline_hazard, onset, high_confidence=high_confidence
        )
        as_share = st.toggle("Show as share of the state's news")
        figure = px.line(
            curve,
            x="coverage_lag_days",
            y="share" if as_share else "articles",
            markers=True,
            hover_data={"coverage_date": True},
            labels={
                "coverage_lag_days": "Days after NOAA onset",
                "articles": "Articles",
                "share": "Share of the state's news",
            },
        )
        if as_share:
            figure.update_yaxes(tickformat=".1%")
        figure.add_vline(x=0, line_dash="dash", annotation_text="NOAA onset")
        figure.update_layout(height=420, margin={"t": 30})
        st.plotly_chart(figure, width="stretch")

        impact = dd.onset_impact(followup, state, timeline_hazard, onset)
        if impact:
            deaths = "unknown" if pd.isna(impact["deaths"]) else f"{impact['deaths']:,.0f}"
            st.caption(
                f"NOAA recorded {impact['noaa_events']:,.0f} events starting {onset}: "
                f"{deaths} deaths and ${impact['damage_usd']:,.0f} in damage. "
                "Gaps in the line are days with no coverage row."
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
    st.metric("Latest 15-minute window", f"{window_end:%Y-%m-%d %H:%M} UTC")
    left, right = st.columns(2)
    top = latest.head(10).assign(
        label=lambda frame: frame["state"] + " " + frame["disaster_type"].map(hazard_label)
    )
    figure = px.bar(
        top.astype({"articles": float}),
        x="articles",
        y="label",
        orientation="h",
        labels={"articles": "Articles in the latest window", "label": ""},
    )
    figure.update_layout(height=360, margin={"t": 10}, yaxis={"autorange": "reversed"})
    left.plotly_chart(figure, width="stretch")
    figure = px.line(
        series.astype({"articles": float}),
        x="window_start",
        y="articles",
        labels={"window_start": "", "articles": "Disaster articles per window"},
    )
    figure.update_layout(height=360, margin={"t": 10})
    right.plotly_chart(figure, width="stretch")

    st.subheader("Model check")
    scores = dd.live_scores(load_scores(today - timedelta(days=1), today))
    if scores.empty:
        st.caption("No model scores yet. The coverage model (bundle 5) will fill this in.")
    else:
        st.caption(
            "Observed articles today divided by what the model expected. "
            "Below 1 means less coverage than predicted."
        )
        st.dataframe(
            scores,
            hide_index=True,
            width="stretch",
            column_config={
                "predicted": st.column_config.NumberColumn(format="%.0f"),
                "ratio": st.column_config.NumberColumn("observed / predicted", format="%.2f"),
            },
        )


with live_tab:
    live_panel()

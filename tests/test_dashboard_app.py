"""Render the dashboard with stubbed serving reads, so it runs without Postgres."""

import json
import random
from contextlib import nullcontext
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

import pandas as pd
import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

from news_and_bias.config import FOLLOWUP_DAYS
from news_and_bias.serving import postgres

APP = str(Path(__file__).resolve().parents[1] / "dashboard/app.py")


def load_seed():
    import importlib.util

    spec = importlib.util.spec_from_file_location(
        "seed_dashboard", Path(__file__).resolve().parents[1] / "scripts/seed_dashboard.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def stub_reads(monkeypatch, daily, followup, live, scores, baseline=(), source="synthetic"):
    def by_date(rows):
        return lambda _connection, start, end, *args, **kwargs: [
            row for row in rows if start <= row["coverage_date"] <= end
        ]

    dates = [row["coverage_date"] for row in daily]
    monkeypatch.setattr(postgres, "connect_postgres", lambda *args: nullcontext())
    monkeypatch.setattr(
        postgres,
        "read_historical_bounds",
        lambda _connection: (min(dates), max(dates)) if dates else None,
    )
    monkeypatch.setattr(postgres, "read_metadata", lambda _connection, _key: source)
    monkeypatch.setattr(postgres, "read_historical_daily", by_date(daily))
    monkeypatch.setattr(postgres, "read_historical_baseline", by_date(baseline))
    monkeypatch.setattr(postgres, "read_historical_followup", by_date(followup))
    monkeypatch.setattr(postgres, "read_live_coverage", by_date(live))
    monkeypatch.setattr(postgres, "read_coverage_scores", by_date(scores))
    st.cache_data.clear()


@pytest.fixture
def seed():
    return load_seed()


def test_dashboard_renders_seeded_data(monkeypatch, seed):
    daily, followup = seed.historical_rows(random.Random(42))
    now = datetime.now(UTC)
    live = seed.live_rows(random.Random(7), now)
    stub_reads(
        monkeypatch,
        daily,
        followup,
        live,
        # Postgres fills scored_at when the seed script inserts these.
        [row | {"scored_at": now} for row in seed.score_rows(random.Random(1), live)],
        baseline=seed.baseline_rows(random.Random(3)),
    )

    app = AppTest.from_file(APP, default_timeout=60).run()
    assert not app.exception
    assert not app.error
    assert any(
        "Synthetic sample data" in block.value and "1 with some GKG files missing" in block.value
        for block in app.markdown
    )
    assert [tab.label for tab in app.tabs] == [
        "Coverage gap",
        "Disaster timeline",
        "Live",
        "Findings",
        "Glossary",
    ]
    # With data loaded, the only notice left is the empty Findings tab.
    assert [info.value.startswith("No findings yet") for info in app.info] == [True]
    assert any("Latest 15-minute window" in block.value for block in app.markdown)
    # Texas county rows must not inflate the state total in the table.
    table = app.dataframe[0].value
    tx = table[table["state_name"] == "Texas"].iloc[0]
    tx_state_rows = [
        r
        for r in daily
        if r["state"] == "TX" and r["disaster_type"] == "flood" and r.get("county_fips") is None
    ]
    assert tx["articles"] == sum(
        r["article_count"] or r["observed_article_count"] for r in tx_state_rows
    )


def gap_row(state, articles, day=date(2025, 7, 5), **values):
    row = {
        "state": state,
        "county_fips": None,
        "coverage_date": day,
        "disaster_type": "flood",
        "noaa_event_count": 1,
        "property_damage_usd": None,
        "crop_damage_usd": None,
        "deaths": 1,
        "injuries": None,
        "observed_article_count": articles,
        "article_count": articles,
        "baseline_article_count": 1000,
        "observed_baseline_article_count": 1000,
        "high_confidence_article_count": None,
        "gkg_files_received": 96,
        "gkg_day_complete": True,
    }
    return {**row, **values}


def onset_window(state, articles, onset=date(2025, 7, 5), days=None, **values):
    """One onset's follow-up rows; days maps a lag to the values that differ on that day."""
    return [
        gap_row(state, articles, onset + timedelta(days=lag), **values)
        | {"event_start_date": onset, "coverage_lag_days": lag}
        | (days or {}).get(lag, {})
        for lag in range(FOLLOWUP_DAYS + 1)
    ]


def test_dashboard_survives_a_zero_typical_ratio(monkeypatch):
    # Most disasters got no articles, so the median ratio is 0 and no gap can be computed.
    stub_reads(
        monkeypatch,
        [gap_row("TX", 0), gap_row("NY", 0), gap_row("AZ", 10)],
        [*onset_window("TX", 0), *onset_window("NY", 0), *onset_window("AZ", 10)],
        [],
        [],
        source=None,
    )

    app = AppTest.from_file(APP, default_timeout=60).run()
    assert not app.exception
    assert any("can't be computed" in caption.value for caption in app.caption)
    assert app.radio(key="metric").value == "Articles"
    table = app.dataframe[0].value.set_index("state_name")
    assert table["articles"].tolist() == [10, 0, 0]
    assert table["coverage_index"].isna().all()


def test_dashboard_flags_days_with_no_news_data(monkeypatch):
    day = date(2025, 7, 5)
    missing = {
        "observed_article_count": None,
        "article_count": None,
        "gkg_files_received": 0,
        "gkg_day_complete": False,
    }
    # July 5 has no GKG files. Onsets that day can't be scored; those after it can.
    later = day + timedelta(days=1)
    daily = [
        gap_row("TX", None, deaths=100, **missing),
        # California's only harm is on the missing day.
        gap_row("CA", None, deaths=3, **missing),
        gap_row("TX", 10, later),
        gap_row("NY", 50, later),
        gap_row("AZ", 20, later),
    ]
    followup = [
        *onset_window("TX", 10, deaths=100, days={0: missing}),
        *onset_window("CA", 10, deaths=3, days={0: missing}),
        *onset_window("TX", 10, later),
        *onset_window("NY", 50, later),
        *onset_window("AZ", 20, later),
    ]
    stub_reads(monkeypatch, daily, followup, [], [], source="batch run data/curated/run-1")

    app = AppTest.from_file(APP, default_timeout=60).run()
    assert app.date_input(key="gap_dates").value == (later, later)
    # Earlier loaded dates remain available for inspecting incompleteness.
    app.date_input(key="gap_dates").set_value((day, later)).run()
    assert not app.exception
    assert any(
        "Real data" in block.value and "1 with no news data" in block.value
        for block in app.markdown
    )
    assert any("no GKG files at all" in caption.value for caption in app.caption)
    assert any("1 disaster is left out" in caption.value for caption in app.caption)
    table = app.dataframe[0].value.set_index("state_name")
    # Texas keeps a gap from its complete onset: 10 articles a day per death, median 20.
    assert table.loc["Texas", "missing_days"] == 1
    assert table.loc["Texas", "coverage_index"] == 0.5
    assert pd.isna(table.loc["California", "coverage_index"])


def test_dashboard_explains_unscored_confidence_days(monkeypatch):
    daily = [
        gap_row("TX", 10, high_confidence_article_count=10),
        gap_row("TX", 20, date(2025, 7, 6), deaths=100),
        gap_row("NY", 50, high_confidence_article_count=50),
    ]
    unscored = {"high_confidence_article_count": None}
    followup = [
        *onset_window("TX", 10, deaths=1, high_confidence_article_count=10, days={1: unscored}),
        *onset_window("TX", 20, date(2025, 7, 6), deaths=100, days={0: unscored}),
        *onset_window("NY", 50, high_confidence_article_count=50),
    ]
    stub_reads(monkeypatch, daily, followup, [], [], source="batch run real")
    app = AppTest.from_file(APP, default_timeout=60).run()
    app.toggle(key="gap_confidence").set_value(True).run()
    assert not app.exception
    assert any("no confidence scores" in caption.value for caption in app.caption)
    table = app.dataframe[0].value.set_index("state_name")
    assert table.loc["Texas", "unscored_days"] == 1
    assert table.loc["Texas", "missing_days"] == 0
    assert pd.isna(table.loc["Texas", "coverage_index"])
    assert pd.isna(table.loc["Texas", "share"])
    assert table.loc["New York", "coverage_index"] == 1


def test_dashboard_explains_empty_tables(monkeypatch):
    stub_reads(monkeypatch, [], [], [], [])

    app = AppTest.from_file(APP, default_timeout=60).run()
    assert not app.exception
    messages = " ".join(info.value for info in app.info)
    assert "No historical data yet" in messages
    assert "No disaster onsets" in messages
    assert "No live windows" in messages


def test_dashboard_reports_unreachable_database(monkeypatch):
    def refuse(*args):
        raise postgres.psycopg.OperationalError("connection refused")

    monkeypatch.setattr(postgres, "connect_postgres", refuse)
    st.cache_data.clear()

    app = AppTest.from_file(APP, default_timeout=60).run()
    assert not app.exception
    assert "Can't reach the serving database" in app.error[0].value


def test_dashboard_explains_partial_onset_day_beyond_selected_dates(monkeypatch):
    partial = {
        "article_count": None,
        "observed_article_count": 3,
        "gkg_files_received": 80,
        "gkg_day_complete": False,
    }
    # Selected date is complete; only the TX follow-up window has a partial day.
    stub_reads(
        monkeypatch,
        [gap_row("TX", 10), gap_row("NY", 10)],
        [*onset_window("TX", 10, days={7: partial}), *onset_window("NY", 10)],
        [],
        [],
        source="real",
    )
    app = AppTest.from_file(APP, default_timeout=60).run()
    assert not app.exception
    table = app.dataframe[0].value.set_index("state_name")
    assert table.loc["Texas", "partial_days"] == 0
    assert table.loc["Texas", "excluded_partial_days"] == 1
    assert table.loc["Texas", "incomplete_onsets"] == 1
    assert pd.isna(table.loc["Texas", "coverage_index"])
    assert table.loc["New York", "coverage_index"] == 1
    captions = " ".join(caption.value for caption in app.caption)
    assert "1 disaster is left out" in captions
    assert "partial or no GKG files" in captions
    assert "entire window" in captions
    assert "count only the articles that arrived" not in captions
    specs = [json.loads(chart.proto.spec) for chart in app.get("plotly_chart")]
    assert "incomplete news for 1 day" in json.dumps(specs)


def test_no_harm_shading_is_separate_from_unavailable_news_share(monkeypatch):
    day, later = date(2025, 7, 5), date(2025, 7, 6)
    partial = {
        "article_count": None,
        "observed_article_count": 3,
        "gkg_files_received": 80,
        "gkg_day_complete": False,
    }
    daily = [
        gap_row("TX", 3, day, deaths=0, **partial),
        gap_row("NY", 3, day, **partial),
        gap_row("TX", 10, later, deaths=0),
        gap_row("NY", 10, later),
    ]
    stub_reads(monkeypatch, daily, onset_window("NY", 10, later), [], [], source="real")
    app = AppTest.from_file(APP, default_timeout=60).run()
    assert not app.exception
    assert app.date_input(key="gap_dates").value == (later, later)
    assert any("first complete news day" in caption.value for caption in app.caption)
    app.date_input(key="gap_dates").set_value((day, later)).run()
    assert not app.exception

    def texas_trace():
        spec = json.loads(app.get("plotly_chart")[0].proto.spec)
        return next(trace for trace in spec["data"] if "TX" in trace.get("locations", []))

    trace = texas_trace()
    assert trace["colorscale"][0][1] == "#dcdad3"  # No recorded harm, even with partial news.
    assert "no NOAA impact" in json.dumps(trace["customdata"])
    assert "share unavailable" in json.dumps(trace["customdata"])
    assert ":.2%" not in trace["hovertemplate"]
    app.radio(key="metric").set_value("Share of the state's news").run()
    assert not app.exception
    assert texas_trace()["colorscale"][0][1] == "#a9a69d"  # Missing share, not no-harm shading.

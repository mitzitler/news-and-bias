"""Render the dashboard with stubbed serving reads, so it runs without Postgres."""

import random
from contextlib import nullcontext
from datetime import UTC, datetime
from pathlib import Path

import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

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


def stub_reads(monkeypatch, daily, followup, live, scores):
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
    monkeypatch.setattr(postgres, "read_historical_daily", by_date(daily))
    monkeypatch.setattr(postgres, "read_historical_followup", by_date(followup))
    monkeypatch.setattr(postgres, "read_live_coverage", by_date(live))
    monkeypatch.setattr(postgres, "read_coverage_scores", by_date(scores))
    st.cache_data.clear()


@pytest.fixture
def seed():
    return load_seed()


def test_dashboard_renders_seeded_data(monkeypatch, seed):
    daily, followup = seed.historical_rows(random.Random(42))
    live = seed.live_rows(random.Random(7), datetime.now(UTC))
    stub_reads(monkeypatch, daily, followup, live, seed.score_rows(random.Random(1), live))

    app = AppTest.from_file(APP, default_timeout=60).run()
    assert not app.exception
    assert not app.error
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

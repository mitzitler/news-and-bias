import os
from datetime import UTC, date, datetime, timedelta
from types import SimpleNamespace
from uuid import uuid4

import pytest
from psycopg import sql

from news_and_bias.serving.postgres import (
    connect_postgres,
    initialize_postgres,
    upsert_live_baseline,
    upsert_live_coverage,
)
from news_and_bias.stream.handler import BASELINE_METRIC, write_live_batch
from news_and_bias.stream.score_live import check_live_target, read_live_state_days

DAY = date(2030, 1, 15)
FIRST = datetime(2030, 1, 15, 10, tzinfo=UTC)
SECOND = FIRST + timedelta(minutes=15)


@pytest.fixture
def pg_schema():
    """A committed schema, since write_live_batch opens its own connections."""
    dsn = os.getenv("POSTGRES_TEST_DSN")
    if not dsn:
        pytest.skip("Set POSTGRES_TEST_DSN")
    schema_name = f"test_{uuid4().hex}"
    with connect_postgres(dsn) as connection:
        with connection.cursor() as cursor:
            cursor.execute(sql.SQL("CREATE SCHEMA {}").format(sql.Identifier(schema_name)))
            cursor.execute(
                sql.SQL("SET LOCAL search_path TO {}").format(sql.Identifier(schema_name))
            )
        initialize_postgres(connection)
    try:
        yield dsn, schema_name
    finally:
        with connect_postgres(dsn) as connection:
            with connection.cursor() as cursor:
                cursor.execute(
                    sql.SQL("DROP SCHEMA {} CASCADE").format(sql.Identifier(schema_name))
                )


def state_days(dsn, schema_name, day=DAY):
    with connect_postgres(dsn) as connection:
        with connection.cursor() as cursor:
            cursor.execute(
                sql.SQL("SET LOCAL search_path TO {}").format(sql.Identifier(schema_name))
            )
        return {row["disaster_type"]: row for row in read_live_state_days(connection, day)}


def stream_row(metric, start, count, state="NY"):
    """One aggregate row as the stream's micro-batch carries it."""
    return SimpleNamespace(
        state=state,
        disaster_type=metric,
        window_start_epoch=int(start.timestamp()),
        window_end_epoch=int((start + timedelta(minutes=15)).timestamp()),
        observed_article_count=count,
        observed_source_count=count,
    )


def write_batch(dsn, schema_name, rows):
    write_live_batch(
        SimpleNamespace(collect=lambda: rows), 0, postgres_dsn=dsn, schema_name=schema_name
    )


def test_baseline_only_window_counts_toward_daily_news(pg_schema):
    # Siva's PR 23 repro: window A has news but no disaster, window B has 10 articles and a flood.
    dsn, schema_name = pg_schema
    write_batch(
        dsn,
        schema_name,
        [
            stream_row(BASELINE_METRIC, FIRST, 100),
            stream_row(BASELINE_METRIC, SECOND, 10),
            stream_row("flood", SECOND, 1),
        ],
    )
    rows = state_days(dsn, schema_name)
    assert set(rows) == {"flood"}
    assert rows["flood"]["observed_article_count"] == 1
    assert rows["flood"]["baseline_article_count"] == 110


def window(state, hazard, start, observed, baseline, county_fips=None):
    return {
        "state": state,
        "county_fips": county_fips,
        "coverage_date": start.date(),
        "disaster_type": hazard,
        "window_start": start,
        "window_end": start + timedelta(minutes=15),
        "observed_article_count": observed,
        "baseline_article_count": baseline,
    }


def baseline(state, start, count):
    return {
        "state": state,
        "coverage_date": start.date(),
        "window_start": start,
        "window_end": start + timedelta(minutes=15),
        "baseline_article_count": count,
    }


def test_state_days_count_each_window_baseline_once(pg_schema):
    dsn, schema_name = pg_schema
    third = SECOND + timedelta(minutes=15)
    yesterday = FIRST - timedelta(days=1)
    with connect_postgres(dsn) as connection:
        with connection.cursor() as cursor:
            cursor.execute(
                sql.SQL("SET LOCAL search_path TO {}").format(sql.Identifier(schema_name))
            )
        upsert_live_coverage(
            connection,
            [
                # Two hazards share each window's baseline; it must not be summed twice.
                window("NY", "flood", FIRST, 3, 100),
                window("NY", "wind", FIRST, 2, 100),
                window("NY", "flood", SECOND, 4, 150),
                window("NY", "unmapped_gdelt", SECOND, 9, 150),
                window("NY", "flood", SECOND, 7, 20, county_fips="36061"),
                window("NY", "flood", yesterday, 5, 80),
                # No stored baseline for this window: left out, not counted against zero news.
                window("NY", "flood", third, 6, None),
            ],
        )
        upsert_live_baseline(
            connection,
            [
                baseline("NY", FIRST, 100),
                baseline("NY", SECOND, 150),
                baseline("NY", yesterday, 80),
            ],
        )
    rows = state_days(dsn, schema_name)
    assert set(rows) == {"flood", "wind"}
    assert rows["flood"]["observed_article_count"] == 7
    assert rows["wind"]["observed_article_count"] == 2
    assert {row["baseline_article_count"] for row in rows.values()} == {250}


def test_live_scoring_rejects_models_for_other_targets():
    # Applies to the newest model and to one passed with --model alike.
    check_live_target({"version": "a", "target": "article_count"})
    check_live_target({"version": "older"})  # models saved before targets were recorded
    with pytest.raises(SystemExit, match="high_confidence_article_count"):
        check_live_target({"version": "b", "target": "high_confidence_article_count"})

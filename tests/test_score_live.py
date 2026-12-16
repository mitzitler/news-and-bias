import os
from datetime import UTC, date, datetime, timedelta
from uuid import uuid4

import pytest
from psycopg import sql

from news_and_bias.serving.postgres import (
    connect_postgres,
    initialize_postgres,
    upsert_live_coverage,
)
from news_and_bias.stream.score_live import read_live_state_days

DAY = date(2030, 1, 15)


@pytest.fixture
def pg_connection():
    if not os.getenv("POSTGRES_TEST_DSN"):
        pytest.skip("Set POSTGRES_TEST_DSN")
    with connect_postgres(os.environ["POSTGRES_TEST_DSN"]) as connection:
        with connection.cursor() as cursor:
            schema_name = f"test_{uuid4().hex}"
            cursor.execute(sql.SQL("CREATE SCHEMA {}").format(sql.Identifier(schema_name)))
            cursor.execute(
                sql.SQL("SET LOCAL search_path TO {}").format(sql.Identifier(schema_name))
            )
        try:
            initialize_postgres(connection)
            yield connection
        finally:
            connection.rollback()


def window(state, hazard, start, observed, baseline, county_fips=None, day=DAY):
    return {
        "state": state,
        "county_fips": county_fips,
        "coverage_date": day,
        "disaster_type": hazard,
        "window_start": start,
        "window_end": start + timedelta(minutes=15),
        "observed_article_count": observed,
        "baseline_article_count": baseline,
    }


def test_state_days_count_each_window_baseline_once(pg_connection):
    first = datetime(2030, 1, 15, 10, tzinfo=UTC)
    second = first + timedelta(minutes=15)
    upsert_live_coverage(
        pg_connection,
        [
            # Two hazards share each window's baseline; it must not be summed twice.
            window("NY", "flood", first, 3, 100),
            window("NY", "wind", first, 2, 100),
            window("NY", "flood", second, 4, 150),
            window("NY", "unmapped_gdelt", second, 9, 150),
            window("NY", "flood", second, 7, 20, county_fips="36061"),
            window("NY", "flood", first - timedelta(days=1), 5, 80, day=DAY - timedelta(days=1)),
        ],
    )
    rows = {row["disaster_type"]: row for row in read_live_state_days(pg_connection, DAY)}
    assert set(rows) == {"flood", "wind"}
    assert rows["flood"]["observed_article_count"] == 7
    assert rows["wind"]["observed_article_count"] == 2
    assert {row["baseline_article_count"] for row in rows.values()} == {250}

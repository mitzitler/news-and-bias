"""PR 5 follow-ups: lowercase hazards, streamed unbounded loads, event reads, partial reloads.

Database tests run with POSTGRES_TEST_DSN against an isolated Postgres instance.
"""

import os
import sys
from datetime import date, timedelta
from unittest.mock import Mock
from uuid import uuid4

import psycopg
import pytest
from psycopg import sql
from psycopg.conninfo import make_conninfo
from pyspark.sql import SparkSession

from news_and_bias.serving import postgres
from news_and_bias.serving.postgres import (
    _prepare_row,
    connect_postgres,
    initialize_postgres,
    load_historical_parquet,
    read_historical_daily,
    read_historical_followup,
    replace_historical_daily,
    replace_historical_followup,
)

DAY = date(2031, 3, 10)


@pytest.fixture
def schema_dsn():
    dsn = os.getenv("POSTGRES_TEST_DSN")
    if not dsn:
        pytest.skip("Set POSTGRES_TEST_DSN")
    schema_name = f"test_{uuid4().hex}"
    with connect_postgres(dsn) as connection:
        connection.execute(sql.SQL("CREATE SCHEMA {}").format(sql.Identifier(schema_name)))
        connection.execute(
            sql.SQL("SET LOCAL search_path TO {}").format(sql.Identifier(schema_name))
        )
        initialize_postgres(connection)
        # Running the schema twice must not add the lowercase CHECK twice.
        initialize_postgres(connection)
    try:
        yield make_conninfo(dsn, options=f"-c search_path={schema_name}")
    finally:
        with connect_postgres(dsn) as connection:
            connection.execute(
                sql.SQL("DROP SCHEMA {} CASCADE").format(sql.Identifier(schema_name))
            )


def daily(day: date, hazard: str = "flood", count: int = 1, state: str = "TX") -> dict:
    return {
        "state": state,
        "coverage_date": day,
        "disaster_type": hazard,
        "observed_article_count": count,
    }


def test_writers_reject_capitalized_hazards():
    with pytest.raises(ValueError, match="lowercase"):
        _prepare_row("historical_daily", daily(DAY, "Flood"))
    assert _prepare_row("historical_daily", daily(DAY, "unmapped_gdelt"))


def test_schema_rejects_capitalized_hazards_in_every_table(schema_dsn):
    with connect_postgres(schema_dsn) as connection:
        names = [
            row["conname"]
            for row in connection.execute(
                "SELECT conname FROM pg_constraint "
                "WHERE connamespace = current_schema()::regnamespace AND conname LIKE %s "
                "ORDER BY conname",
                ("%\\_disaster\\_type\\_lowercase",),
            ).fetchall()
        ]
        assert names == [
            f"{table}_disaster_type_lowercase"
            for table in sorted(
                ("historical_daily", "historical_followup", "live_coverage", "coverage_scores")
            )
        ]
        with pytest.raises(psycopg.errors.CheckViolation, match="lowercase"):
            connection.execute(
                "INSERT INTO historical_daily (state, coverage_date, disaster_type) "
                "VALUES ('TX', %s, 'Flood')",
                (DAY,),
            )


def test_unbounded_replace_streams_through_staging(schema_dsn):
    consumed = []

    def rows():
        for offset in range(5):
            consumed.append(offset)
            yield daily(DAY + timedelta(days=offset), count=10 + offset)

    with connect_postgres(schema_dsn) as connection:
        replace_historical_daily(
            connection,
            [
                daily(DAY + timedelta(days=2), count=99),  # inside the new range: replaced
                daily(DAY + timedelta(days=2), "heat", 5),  # inside, absent now: removed
                daily(DAY + timedelta(days=30), count=7),  # outside: kept
            ],
        )
        assert replace_historical_daily(connection, rows(), batch_size=2) == 5
        assert consumed == list(range(5))
        stored = read_historical_daily(connection, DAY, DAY + timedelta(days=30))
        assert {(row["coverage_date"], row["observed_article_count"]) for row in stored} == {
            *((DAY + timedelta(days=n), 10 + n) for n in range(5)),
            (DAY + timedelta(days=30), 7),
        }
        # The staging table is gone, so a second load in the same transaction works too.
        assert replace_historical_daily(connection, iter(())) == 0
        assert replace_historical_daily(connection, [daily(DAY, count=1)]) == 1
        with pytest.raises(ValueError, match="lowercase"):
            replace_historical_daily(connection, [daily(DAY, "Flood")])


def test_followup_reader_pulls_one_event_window(schema_dsn):
    onsets = (DAY, DAY + timedelta(days=1))
    with connect_postgres(schema_dsn) as connection:
        replace_historical_followup(
            connection,
            [
                {
                    "state": "TX",
                    "coverage_date": onset + timedelta(days=lag),
                    "disaster_type": hazard,
                    "event_start_date": onset,
                    "coverage_lag_days": lag,
                    "observed_article_count": lag,
                }
                for onset in onsets
                for hazard in ("flood", "tornado")
                for lag in range(15)
            ],
        )
        window = read_historical_followup(
            connection,
            DAY,
            DAY + timedelta(days=14),
            state="TX",
            event_start_date=DAY,
            disaster_type="flood",
        )
        assert len(window) == 15
        assert {row["event_start_date"] for row in window} == {DAY}
        assert sorted(row["coverage_lag_days"] for row in window) == list(range(15))
        both_hazards = read_historical_followup(
            connection, DAY, DAY + timedelta(days=14), event_start_date=DAY
        )
        assert len(both_hazards) == 30
        # Without the event filter, overlapping onsets share coverage dates.
        assert len(read_historical_followup(connection, DAY, DAY + timedelta(days=14))) == 58


def test_partial_parquet_reload_skips_rows_outside_range(schema_dsn, tmp_path, monkeypatch):
    monkeypatch.setenv("PYSPARK_PYTHON", sys.executable)
    monkeypatch.setenv("PYSPARK_DRIVER_PYTHON", sys.executable)
    spark = (
        SparkSession.builder.master("local[1]")
        .config("spark.sql.session.timeZone", "UTC")
        .config("spark.ui.enabled", "false")
        .getOrCreate()
    )
    days = [DAY + timedelta(days=n) for n in range(3)]
    spark.createDataFrame(
        [("TX", day, "flood", 20 + n) for n, day in enumerate(days)],
        "state string, coverage_date date, disaster_type string, observed_article_count long",
    ).write.parquet(str(tmp_path / "daily"))
    spark.createDataFrame(
        [("TX", day, "flood", day, 0) for day in days],
        "state string, coverage_date date, disaster_type string, event_start_date date, "
        "coverage_lag_days int",
    ).write.parquet(str(tmp_path / "followup"))
    with connect_postgres(schema_dsn) as connection:
        replace_historical_daily(connection, [daily(day, count=1) for day in days])

    def load(**kwargs):
        return load_historical_parquet(
            spark,
            str(tmp_path / "daily"),
            str(tmp_path / "followup"),
            dsn=schema_dsn,
            start_date=days[1],
            end_date=days[1],
            **kwargs,
        )

    with pytest.raises(ValueError, match="outside"):
        load()
    assert load(skip_outside_range=True) == (1, 1)
    with connect_postgres(schema_dsn) as connection:
        stored = read_historical_daily(connection, days[0], days[-1])
    assert {(row["coverage_date"], row["observed_article_count"]) for row in stored} == {
        (days[0], 1),
        (days[1], 21),
        (days[2], 1),
    }
    with pytest.raises(ValueError, match="skip_outside_range"):
        load_historical_parquet(spark, "d", "f", skip_outside_range=True)


def test_cli_skip_outside_range_needs_bounds_and_is_forwarded(monkeypatch, capsys):
    spark = Mock()
    loader = Mock(return_value=(0, 0))
    monkeypatch.setattr(SparkSession.Builder, "getOrCreate", lambda _builder: spark)
    monkeypatch.setattr(postgres, "load_historical_parquet", loader)
    argv = ["postgres", "load-historical", "--input", "run", "--skip-outside-range"]
    monkeypatch.setattr(sys, "argv", argv)
    with pytest.raises(SystemExit):
        postgres.main()
    assert "--skip-outside-range requires --start and --end" in capsys.readouterr().err

    monkeypatch.setattr(sys, "argv", [*argv, "--start", "2025-07-05", "--end", "2025-07-06"])
    postgres.main()
    loader.assert_called_once_with(
        spark,
        "run/daily",
        "run/followup",
        batch_size=1000,
        start_date=date(2025, 7, 5),
        end_date=date(2025, 7, 6),
        skip_outside_range=True,
        baseline_path="run/baseline",
    )

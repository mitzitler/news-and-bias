"""Run with POSTGRES_TEST_DSN against an isolated Postgres instance."""

import os
from datetime import UTC, date, datetime, timedelta
from decimal import Decimal
from uuid import uuid4

import psycopg
import pytest
from psycopg import sql
from psycopg.conninfo import make_conninfo
from pyspark.sql import Row, SparkSession
from pyspark.sql import types as T

from news_and_bias.serving.postgres import (
    HISTORICAL_DAILY_COLUMNS,
    HISTORICAL_FOLLOWUP_COLUMNS,
    _prepare_row,
    connect_postgres,
    initialize_postgres,
    load_historical_parquet,
    read_coverage_scores,
    read_historical_baseline,
    read_historical_bounds,
    read_historical_daily,
    read_historical_followup,
    read_live_coverage,
    read_metadata,
    replace_historical_baseline,
    replace_historical_coverage,
    replace_historical_daily,
    replace_historical_followup,
    upsert_coverage_scores,
    upsert_live_coverage,
    write_metadata,
)


@pytest.fixture
def schema_connection():
    if not os.getenv("POSTGRES_TEST_DSN"):
        pytest.skip("Set POSTGRES_TEST_DSN")
    with connect_postgres(os.environ["POSTGRES_TEST_DSN"]) as connection:
        schema_name = f"test_{uuid4().hex}"
        with connection.cursor() as cursor:
            cursor.execute(sql.SQL("CREATE SCHEMA {}").format(sql.Identifier(schema_name)))
            # Everything in this schema is rolled back when the test finishes.
            cursor.execute(
                sql.SQL("SET LOCAL search_path TO {}").format(sql.Identifier(schema_name))
            )
        try:
            yield connection
        finally:
            connection.rollback()


@pytest.fixture
def pg_connection(schema_connection):
    initialize_postgres(schema_connection)
    return schema_connection


def test_serving_contract_tables_and_roundtrips(pg_connection) -> None:
    connection = pg_connection
    with connection.cursor() as cursor:
        cursor.execute(
            "SELECT to_regclass('historical_daily'), to_regclass('historical_followup'), "
            "to_regclass('live_coverage'), to_regclass('coverage_scores')"
        )
        assert all(cursor.fetchone().values())

    day = date(2030, 1, 15)
    daily = {
        "state": "NY",
        "coverage_date": day,
        "disaster_type": "flood",
        "within_noaa_window": True,
        "noaa_event_count": 2,
        "noaa_event_types": ["Flash Flood", "Flood"],
        "observed_article_count": 0,
        "gkg_files_received": 1,
        "gkg_day_complete": False,
        "article_count": None,
        "high_confidence_article_count": 0,
    }
    assert read_historical_bounds(connection) is None
    assert replace_historical_daily(connection, [daily]) == 1
    daily_rows = read_historical_daily(connection, day, day, "NY")
    assert len(daily_rows) == 1
    assert daily_rows[0]["disaster_type"] == "flood"
    assert daily_rows[0]["within_noaa_window"] is True
    assert daily_rows[0]["noaa_event_types"] == ["Flash Flood", "Flood"]
    assert daily_rows[0]["observed_article_count"] == 0
    assert daily_rows[0]["article_count"] is None
    assert daily_rows[0]["high_confidence_article_count"] == 0

    followup = {
        "state": "NY",
        "coverage_date": day,
        "disaster_type": "flood",
        "event_start_date": date(2030, 1, 1),
        "coverage_lag_days": 14,
        "noaa_event_count": 2,
        "noaa_event_types": ["Flash Flood"],
        "gkg_files_received": 96,
        "gkg_day_complete": True,
        "article_count": 4,
    }
    assert replace_historical_followup(connection, [followup]) == 1
    followup_rows = read_historical_followup(connection, day, day, "NY")
    assert len(followup_rows) == 1
    assert followup_rows[0]["coverage_lag_days"] == 14
    assert followup_rows[0]["article_count"] == 4
    # Daily and follow-up tables remain completely isolated.
    assert len(read_historical_daily(connection, day, day, "NY")) == 1
    assert read_historical_bounds(connection) == (day, day)

    window_start = datetime(2030, 1, 15, tzinfo=UTC)
    window_end = datetime(2030, 1, 16, tzinfo=UTC)
    live = {
        "state": "NY",
        "coverage_date": day,
        "disaster_type": "flood",
        "window_start": window_start,
        "window_end": window_end,
        "observed_article_count": 2,
        "high_confidence_article_count": 1,
    }
    upsert_live_coverage(connection, [live])
    live["observed_article_count"] = 3
    upsert_live_coverage(connection, [live])
    live_rows = read_live_coverage(connection, day, day, "NY")
    assert len(live_rows) == 1
    assert live_rows[0]["observed_article_count"] == 3
    assert live_rows[0]["high_confidence_article_count"] == 1

    score = {
        "state": "NY",
        "coverage_date": day,
        "disaster_type": "flood",
        "source": "live",
        "model_version": "test-v1",
        "predicted_article_count": Decimal("5.25"),
        "observed_article_count": 3,
    }
    upsert_coverage_scores(connection, [score])
    score["predicted_article_count"] = Decimal("4.75")
    upsert_coverage_scores(connection, [score])
    score_rows = read_coverage_scores(connection, day, day, "NY")
    assert len(score_rows) == 1
    assert score_rows[0]["predicted_article_count"] == Decimal("4.7500")


def test_schema_is_idempotent(pg_connection) -> None:
    initialize_postgres(pg_connection)
    day = date(2030, 1, 15)
    row = {"state": "TX", "coverage_date": day, "disaster_type": "flood", "noaa_event_count": 1}
    replace_historical_daily(pg_connection, [row])
    initialize_postgres(pg_connection)
    assert len(read_historical_daily(pg_connection, day, day)) == 1


def test_baseline_replaces_its_range_and_metadata_upserts(pg_connection) -> None:
    day = date(2030, 1, 15)

    def baseline(state, offset, count):
        return {
            "state": state,
            "coverage_date": day + timedelta(days=offset),
            "baseline_article_count": count,
            "observed_baseline_article_count": count,
            "gkg_files_received": 96,
            "gkg_day_complete": True,
        }

    replace_historical_baseline(pg_connection, [baseline("TX", 0, 10), baseline("TX", 5, 50)])
    replace_historical_baseline(
        pg_connection, [baseline("TX", 0, 20), baseline("NY", 1, 30)], start_date=day,
        end_date=day + timedelta(days=1),
    )  # fmt: skip
    rows = read_historical_baseline(pg_connection, day, day + timedelta(days=5))
    assert sorted((r["state"], r["baseline_article_count"]) for r in rows) == [
        ("NY", 30),
        ("TX", 20),
        ("TX", 50),
    ]
    # A complete count on an incomplete day is rejected; the savepoint keeps the test schema.
    with pytest.raises(psycopg.errors.CheckViolation), pg_connection.transaction():
        replace_historical_baseline(
            pg_connection, [{**baseline("TX", 9, 1), "gkg_day_complete": False}]
        )

    assert read_metadata(pg_connection, "historical_source") is None
    write_metadata(pg_connection, "historical_source", "synthetic")
    write_metadata(pg_connection, "historical_source", "batch run x")
    assert read_metadata(pg_connection, "historical_source") == "batch run x"


@pytest.mark.parametrize(
    ("writer", "base_extra", "bad_changes"),
    [
        (replace_historical_daily, {}, {"gkg_day_complete": True, "gkg_files_received": 95}),
        (replace_historical_daily, {}, {"article_count": 1}),
        (replace_historical_daily, {}, {"observed_article_count": -1}),
        (
            replace_historical_followup,
            {"event_start_date": date(2030, 1, 1), "coverage_lag_days": 14},
            {"coverage_lag_days": 13},
        ),
        (
            upsert_coverage_scores,
            {"source": "live", "predicted_article_count": Decimal("1.0")},
            {"model_version": "   "},
        ),
    ],
)
def test_invalid_historical_rows_roll_back(pg_connection, writer, base_extra, bad_changes) -> None:
    day = date(2030, 1, 15)
    row = {
        "state": "TX",
        "coverage_date": day,
        "disaster_type": "flood",
        **base_extra,
        **bad_changes,
    }
    with pytest.raises(psycopg.errors.CheckViolation), pg_connection.transaction():
        writer(pg_connection, [row])
    assert read_historical_daily(pg_connection, day, day) == []
    assert read_historical_followup(pg_connection, day, day) == []
    assert read_coverage_scores(pg_connection, day, day) == []


def test_atomic_daily_and_followup_rollback_on_error(pg_connection) -> None:
    day = date(2030, 1, 15)
    daily_rows = [{"state": "TX", "coverage_date": day, "disaster_type": "flood"}]
    followup_rows = [
        {
            "state": "TX",
            "coverage_date": day,
            "disaster_type": "flood",
            "event_start_date": date(2030, 1, 1),
            "coverage_lag_days": 14,
        },
        {
            "state": "INVALID",
            "coverage_date": day,
            "disaster_type": "flood",
            "event_start_date": date(2030, 1, 1),
            "coverage_lag_days": 14,
        },
    ]
    with pytest.raises(psycopg.errors.CheckViolation), pg_connection.transaction():
        replace_historical_coverage(pg_connection, daily_rows, followup_rows, batch_size=1)
    assert read_historical_daily(pg_connection, day, day) == []
    assert read_historical_followup(pg_connection, day, day) == []


def test_strict_contract_rejects_aliases_unknown_and_missing_keys() -> None:
    day = date(2030, 1, 15)
    with pytest.raises(ValueError, match="Unknown historical_daily columns: hazard"):
        _prepare_row("historical_daily", {"state": "TX", "coverage_date": day, "hazard": "flood"})
    with pytest.raises(ValueError, match="Unknown historical_daily columns: noaa_flood_records"):
        _prepare_row(
            "historical_daily",
            {
                "state": "TX",
                "coverage_date": day,
                "disaster_type": "flood",
                "noaa_flood_records": 2,
            },
        )
    with pytest.raises(
        ValueError, match="Missing historical_daily required columns: disaster_type"
    ):
        _prepare_row("historical_daily", {"state": "TX", "coverage_date": day})
    with pytest.raises(
        ValueError, match="Missing historical_followup required columns: event_start_date"
    ):
        _prepare_row(
            "historical_followup",
            {"state": "TX", "coverage_date": day, "disaster_type": "tornado"},
        )
    with pytest.raises(ValueError, match="batch_size must be positive"):
        replace_historical_daily(None, [], batch_size=0)
    with pytest.raises(ValueError, match="start_date must be on or before end_date"):
        read_historical_daily(None, date(2030, 1, 16), day)
    with pytest.raises(ValueError, match="limit must be positive"):
        read_live_coverage(None, day, day, limit=0)
    with pytest.raises(ValueError, match="noaa_event_types must be a sequence of strings"):
        _prepare_row(
            "historical_daily",
            {
                "state": "TX",
                "coverage_date": day,
                "disaster_type": "flood",
                "noaa_event_types": [None],
            },
        )


def test_present_none_values_coalesce_to_defaults_without_null_violation(pg_connection) -> None:
    day = date(2030, 1, 15)
    row = Row(
        state="TX",
        coverage_date=day,
        disaster_type="flood",
        within_noaa_window=None,
        noaa_event_count=None,
        noaa_event_types=None,
        gkg_day_complete=None,
        baseline_article_count=None,
        observed_baseline_article_count=30,
    )
    prepared = dict(
        zip(HISTORICAL_DAILY_COLUMNS, _prepare_row("historical_daily", row), strict=True)
    )
    assert prepared["disaster_type"] == "flood"
    assert prepared["within_noaa_window"] is False
    assert prepared["noaa_event_count"] == 0
    assert prepared["noaa_event_types"] == []
    assert prepared["gkg_day_complete"] is False
    assert prepared["baseline_article_count"] is None
    assert prepared["observed_baseline_article_count"] == 30

    assert replace_historical_daily(pg_connection, [row]) == 1
    stored = read_historical_daily(pg_connection, day, day, "TX")[0]
    assert stored["noaa_event_types"] == []
    assert stored["disaster_type"] == "flood"


def test_readers_return_all_rows_by_default_and_error_on_truncation(pg_connection) -> None:
    day = date(2030, 1, 15)
    rows = [
        {"state": "TX", "coverage_date": day, "disaster_type": f"hazard_{idx}"} for idx in range(5)
    ]
    replace_historical_daily(pg_connection, rows)
    assert len(read_historical_daily(pg_connection, day, day)) == 5
    assert len(read_historical_daily(pg_connection, day, day, limit=5)) == 5
    with pytest.raises(ValueError, match="exceeded limit of 3 rows"):
        read_historical_daily(pg_connection, day, day, limit=3)


def test_live_coverage_enforces_utc_date_match(pg_connection) -> None:
    bad_live = {
        "state": "TX",
        "coverage_date": date(2030, 1, 14),
        "disaster_type": "flood",
        "window_start": datetime(2030, 1, 15, 0, 0, tzinfo=UTC),
        "window_end": datetime(2030, 1, 15, 0, 15, tzinfo=UTC),
        "observed_article_count": 1,
    }
    with pytest.raises(psycopg.errors.CheckViolation), pg_connection.transaction():
        upsert_live_coverage(pg_connection, [bad_live])


@pytest.mark.parametrize(
    ("writer", "reader", "extra_values"),
    [
        (replace_historical_daily, read_historical_daily, {}),
        (
            replace_historical_followup,
            read_historical_followup,
            {"event_start_date": date(2030, 1, 1), "coverage_lag_days": 14},
        ),
        (
            upsert_live_coverage,
            read_live_coverage,
            {
                "window_start": datetime(2030, 1, 15, tzinfo=UTC),
                "window_end": datetime(2030, 1, 16, tzinfo=UTC),
            },
        ),
        (
            upsert_coverage_scores,
            read_coverage_scores,
            {"source": "live", "model_version": "county-v1", "predicted_article_count": 5},
        ),
    ],
)
def test_county_rows_do_not_replace_state_or_other_county(
    pg_connection, writer, reader, extra_values
) -> None:
    day = date(2030, 1, 15)
    state_row = {
        "state": "AL",
        "coverage_date": day,
        "disaster_type": "flood",
        "observed_article_count": 100,
        **extra_values,
    }
    first_county = {
        **state_row,
        "county_fips": "01001",
        "county_name": "Autauga",
        "observed_article_count": 2,
    }
    second_county = {**state_row, "county_fips": "01003", "observed_article_count": 3}
    writer(pg_connection, [state_row, first_county, second_county])
    assert len(reader(pg_connection, day, day, geography="all")) == 3
    assert reader(pg_connection, day, day)[0]["observed_article_count"] == 100
    assert len(reader(pg_connection, day, day, geography="county")) == 2
    selected = reader(pg_connection, day, day, county_fips="01001")
    assert len(selected) == 1
    assert selected[0]["county_name"] == "Autauga"
    assert selected[0]["observed_article_count"] == 2
    assert reader(pg_connection, day, day, state="TX", county_fips="01001") == []


@pytest.mark.parametrize("county_fips", [1001, "1001", "AR139", "１２３４５", ""])
def test_ambiguous_county_identifiers_fail_before_write(county_fips) -> None:
    with pytest.raises(ValueError, match="five-digit string"):
        _prepare_row(
            "historical_daily",
            {
                "state": "AL",
                "coverage_date": date(2030, 1, 15),
                "disaster_type": "flood",
                "county_fips": county_fips,
            },
        )


def test_county_metadata_cannot_become_a_state_aggregate() -> None:
    row = {"state": "AL", "coverage_date": date(2030, 1, 15), "disaster_type": "flood"}
    with pytest.raises(ValueError, match="county_name requires county_fips"):
        _prepare_row("historical_daily", {**row, "county_name": "Autauga"})
    with pytest.raises(ValueError, match="geography must"):
        read_historical_daily(None, row["coverage_date"], row["coverage_date"], geography="city")
    with pytest.raises(ValueError, match="cannot be combined"):
        read_historical_daily(
            None,
            row["coverage_date"],
            row["coverage_date"],
            county_fips="01001",
            geography="state",
        )


def test_database_rejects_invalid_county_even_without_python(pg_connection) -> None:
    with pytest.raises(psycopg.errors.CheckViolation), pg_connection.transaction():
        with pg_connection.cursor() as cursor:
            cursor.execute(
                "INSERT INTO historical_daily "
                "(state, coverage_date, disaster_type, county_fips) "
                "VALUES ('AL', '2030-01-15', 'flood', '1001')"
            )


def test_parquet_reload_replaces_stale_rows_atomically(tmp_path, monkeypatch) -> None:
    import sys

    dsn = os.getenv("POSTGRES_TEST_DSN")
    if not dsn:
        pytest.skip("Set POSTGRES_TEST_DSN")
    monkeypatch.setenv("PYSPARK_PYTHON", sys.executable)
    monkeypatch.setenv("PYSPARK_DRIVER_PYTHON", sys.executable)
    monkeypatch.setenv("SPARK_LOCAL_IP", "127.0.0.1")
    schema_name = f"test_{uuid4().hex}"
    schema_dsn = make_conninfo(dsn, options=f"-c search_path={schema_name}")
    with connect_postgres(dsn) as conn:
        with conn.cursor() as cur:
            cur.execute(sql.SQL("CREATE SCHEMA {}").format(sql.Identifier(schema_name)))
            cur.execute(sql.SQL("SET LOCAL search_path TO {}").format(sql.Identifier(schema_name)))
        initialize_postgres(conn)

    day1 = date(2030, 2, 1)
    day2 = date(2030, 2, 2)
    outside_day = date(2030, 2, 3)
    earlier_onset = day1 - timedelta(days=1)

    daily_schema = T.StructType(
        [
            T.StructField("state", T.StringType(), False),
            T.StructField("county_fips", T.StringType(), True),
            T.StructField("county_name", T.StringType(), True),
            T.StructField("coverage_date", T.DateType(), False),
            T.StructField("disaster_type", T.StringType(), False),
            T.StructField("within_noaa_window", T.BooleanType(), True),
            T.StructField("noaa_event_count", T.LongType(), True),
            T.StructField("noaa_event_types", T.ArrayType(T.StringType()), True),
            T.StructField("property_damage_usd", T.LongType(), True),
            T.StructField("crop_damage_usd", T.LongType(), True),
            T.StructField("deaths", T.LongType(), True),
            T.StructField("injuries", T.LongType(), True),
            T.StructField("observed_article_count", T.LongType(), True),
            T.StructField("article_count", T.LongType(), True),
            T.StructField("observed_source_count", T.LongType(), True),
            T.StructField("baseline_article_count", T.LongType(), True),
            T.StructField("observed_baseline_article_count", T.LongType(), True),
            T.StructField("high_confidence_article_count", T.LongType(), True),
            T.StructField("gkg_files_received", T.IntegerType(), True),
            T.StructField("gkg_day_complete", T.BooleanType(), True),
        ]
    )
    followup_schema = T.StructType(
        [
            T.StructField("state", T.StringType(), False),
            T.StructField("county_fips", T.StringType(), True),
            T.StructField("county_name", T.StringType(), True),
            T.StructField("coverage_date", T.DateType(), False),
            T.StructField("disaster_type", T.StringType(), False),
            T.StructField("event_start_date", T.DateType(), False),
            T.StructField("coverage_lag_days", T.IntegerType(), False),
            T.StructField("noaa_event_count", T.LongType(), True),
            T.StructField("noaa_event_types", T.ArrayType(T.StringType()), True),
            T.StructField("property_damage_usd", T.LongType(), True),
            T.StructField("crop_damage_usd", T.LongType(), True),
            T.StructField("deaths", T.LongType(), True),
            T.StructField("injuries", T.LongType(), True),
            T.StructField("observed_article_count", T.LongType(), True),
            T.StructField("article_count", T.LongType(), True),
            T.StructField("observed_source_count", T.LongType(), True),
            T.StructField("baseline_article_count", T.LongType(), True),
            T.StructField("observed_baseline_article_count", T.LongType(), True),
            T.StructField("high_confidence_article_count", T.LongType(), True),
            T.StructField("gkg_files_received", T.IntegerType(), True),
            T.StructField("gkg_day_complete", T.BooleanType(), True),
        ]
    )
    assert tuple(f.name for f in daily_schema) == HISTORICAL_DAILY_COLUMNS
    assert tuple(f.name for f in followup_schema) == HISTORICAL_FOLLOWUP_COLUMNS

    spark = (
        SparkSession.builder.master("local[1]")
        .appName("test-postgres-parquet-reload")
        .config("spark.sql.session.timeZone", "UTC")
        .config("spark.driver.host", "127.0.0.1")
        .config("spark.driver.bindAddress", "127.0.0.1")
        .getOrCreate()
    )
    try:
        # Keep an outside_day daily row AND an earlier-onset followup cohort overlapping day1.
        with connect_postgres(dsn) as conn:
            with conn.cursor() as cur:
                cur.execute(
                    sql.SQL("SET LOCAL search_path TO {}").format(sql.Identifier(schema_name))
                )
            replace_historical_daily(
                conn, [{"state": "CA", "coverage_date": outside_day, "disaster_type": "wildfire"}]
            )
            replace_historical_followup(
                conn,
                [
                    {
                        "state": "CA",
                        "coverage_date": day1,
                        "disaster_type": "wildfire",
                        "event_start_date": earlier_onset,
                        "coverage_lag_days": 1,
                        "observed_article_count": 7,
                    }
                ],
            )

        daily_dir = str(tmp_path / "daily")
        followup_dir = str(tmp_path / "followup")

        def write_fixture(daily_tuples, followup_tuples) -> None:
            spark.createDataFrame(daily_tuples, daily_schema).write.mode("overwrite").parquet(
                daily_dir
            )
            spark.createDataFrame(followup_tuples, followup_schema).write.mode("overwrite").parquet(
                followup_dir
            )

        def run_load() -> tuple[int, int]:
            daily_df = spark.read.parquet(daily_dir)
            followup_df = spark.read.parquet(followup_dir)
            with connect_postgres(dsn) as conn:
                with conn.cursor() as cur:
                    cur.execute(
                        sql.SQL("SET LOCAL search_path TO {}").format(sql.Identifier(schema_name))
                    )
                return replace_historical_coverage(
                    conn,
                    daily_df.toLocalIterator(),
                    followup_df.toLocalIterator(),
                    daily_range=(day1, day2),
                    followup_range=(day1, day2),
                )

        # First load: TX flood + TX unmapped_gdelt (noise tag) + TX flood followup.
        write_fixture(
            [
                (
                    "TX",
                    None,
                    None,
                    day1,
                    "flood",
                    True,
                    2,
                    ["Flash Flood"],
                    500,
                    0,
                    1,
                    0,
                    4,
                    4,
                    2,
                    20,
                    20,
                    None,
                    96,
                    True,
                ),
                (
                    "TX",
                    None,
                    None,
                    day2,
                    "unmapped_gdelt",
                    False,
                    None,
                    None,
                    None,
                    None,
                    None,
                    None,
                    1,
                    None,
                    1,
                    10,
                    10,
                    None,
                    12,
                    None,
                ),
            ],
            [
                (
                    "TX",
                    None,
                    None,
                    day1,
                    "flood",
                    day1,
                    0,
                    2,
                    ["Flash Flood"],
                    500,
                    0,
                    1,
                    0,
                    4,
                    4,
                    2,
                    20,
                    20,
                    None,
                    96,
                    True,
                ),
                (
                    "TX",
                    None,
                    None,
                    day2,
                    "flood",
                    day1,
                    1,
                    2,
                    ["Flash Flood"],
                    500,
                    0,
                    1,
                    0,
                    2,
                    None,
                    1,
                    None,
                    10,
                    None,
                    12,
                    False,
                ),
            ],
        )
        assert run_load() == (2, 2)

        # Second load drops unmapped_gdelt from daily and drops day2 from followup.
        write_fixture(
            [
                (
                    "TX",
                    None,
                    None,
                    day1,
                    "flood",
                    True,
                    2,
                    ["Flash Flood"],
                    500,
                    0,
                    1,
                    0,
                    5,
                    5,
                    2,
                    20,
                    20,
                    None,
                    96,
                    True,
                ),
            ],
            [
                (
                    "TX",
                    None,
                    None,
                    day1,
                    "flood",
                    day1,
                    0,
                    2,
                    ["Flash Flood"],
                    500,
                    0,
                    1,
                    0,
                    5,
                    5,
                    2,
                    20,
                    20,
                    None,
                    96,
                    True,
                ),
            ],
        )
        assert run_load() == (1, 1)

        with connect_postgres(dsn) as conn:
            with conn.cursor() as cur:
                cur.execute(
                    sql.SQL("SET LOCAL search_path TO {}").format(sql.Identifier(schema_name))
                )
            daily_after = read_historical_daily(conn, day1, outside_day)
            followup_after = read_historical_followup(conn, day1, outside_day)
        assert [
            (r["coverage_date"], r["disaster_type"], r["observed_article_count"])
            for r in daily_after
        ] == [
            (outside_day, "wildfire", None),
            (day1, "flood", 5),
        ]
        # Earlier onset (event_start_date=2030-01-31) must survive reloads of [day1, day2].
        assert [
            (
                r["coverage_date"],
                r["event_start_date"],
                r["disaster_type"],
                r["observed_article_count"],
            )
            for r in followup_after
        ] == [
            (day1, earlier_onset, "wildfire", 7),
            (day1, day1, "flood", 5),
        ]
        # Explicit range clears stale followup rows while preserving earlier onset cohorts.
        write_fixture(
            [
                (
                    "TX",
                    None,
                    None,
                    day1,
                    "flood",
                    True,
                    2,
                    ["Flash Flood"],
                    500,
                    0,
                    1,
                    0,
                    6,
                    6,
                    2,
                    20,
                    20,
                    None,
                    96,
                    True,
                ),
            ],
            [],
        )
        assert load_historical_parquet(
            spark, daily_dir, followup_dir, dsn=schema_dsn, start_date=day1, end_date=day2
        ) == (1, 0)
        with connect_postgres(schema_dsn) as conn:
            assert [
                (r["coverage_date"], r["observed_article_count"])
                for r in read_historical_daily(conn, day1, outside_day)
            ] == [(outside_day, None), (day1, 6)]
            assert [
                (r["event_start_date"], r["observed_article_count"])
                for r in read_historical_followup(conn, day1, outside_day)
            ] == [(earlier_onset, 7)]

        # An interrupted baseline is not a legacy run: reject it without changing any table.
        baseline_dir = tmp_path / "baseline"
        spark.createDataFrame(
            [("TX", day1, 100, 100, 96, True)],
            "state string, coverage_date date, baseline_article_count long, "
            "observed_baseline_article_count long, gkg_files_received int, "
            "gkg_day_complete boolean",
        ).write.parquet(str(baseline_dir))
        with connect_postgres(schema_dsn) as conn:
            replace_historical_baseline(
                conn,
                [
                    {
                        "state": "TX",
                        "coverage_date": day1,
                        "baseline_article_count": 50,
                        "observed_baseline_article_count": 50,
                        "gkg_files_received": 96,
                        "gkg_day_complete": True,
                    }
                ],
            )

        def snapshot():
            with connect_postgres(schema_dsn) as conn:
                return (
                    read_historical_daily(conn, day1, outside_day),
                    read_historical_followup(conn, day1, outside_day),
                    read_historical_baseline(conn, day1, outside_day),
                    read_metadata(conn, "historical_source"),
                )

        previous = snapshot()
        (baseline_dir / "_SUCCESS").unlink()
        for path in (None, str(baseline_dir), str(tmp_path / "typo")):
            with pytest.raises(ValueError, match="missing _SUCCESS"):
                load_historical_parquet(
                    spark,
                    daily_dir,
                    followup_dir,
                    dsn=schema_dsn,
                    start_date=day1,
                    end_date=day2,
                    baseline_path=path,
                )
            assert snapshot() == previous
        # Restore the marker on the fully written fixture: inferred and explicit paths load.
        (baseline_dir / "_SUCCESS").touch()
        for path in (None, str(baseline_dir)):
            assert load_historical_parquet(
                spark,
                daily_dir,
                followup_dir,
                dsn=schema_dsn,
                start_date=day1,
                end_date=day2,
                baseline_path=path,
            ) == (1, 0)
            assert snapshot()[2][0]["baseline_article_count"] == 100
        # Truly absent legacy baseline output remains supported.
        baseline_dir.rename(tmp_path / "saved_baseline")
        assert load_historical_parquet(
            spark, daily_dir, followup_dir, dsn=schema_dsn, start_date=day1, end_date=day2
        ) == (1, 0)
        assert snapshot()[2] == []

        # Reject out-of-range followup event_start_date and roll back the entire reload.
        write_fixture(
            [],
            [
                (
                    "TX",
                    None,
                    None,
                    day1,
                    "flood",
                    earlier_onset,
                    1,
                    2,
                    ["Flash Flood"],
                    500,
                    0,
                    1,
                    0,
                    6,
                    6,
                    2,
                    20,
                    20,
                    None,
                    96,
                    True,
                ),
            ],
        )
        with pytest.raises(ValueError, match="Row event_start_date"):
            load_historical_parquet(
                spark, daily_dir, followup_dir, dsn=schema_dsn, start_date=day1, end_date=day2
            )
        with connect_postgres(schema_dsn) as conn:
            assert [
                (r["coverage_date"], r["observed_article_count"])
                for r in read_historical_daily(conn, day1, outside_day)
            ] == [(outside_day, None), (day1, 6)]
            assert [
                (r["event_start_date"], r["observed_article_count"])
                for r in read_historical_followup(conn, day1, outside_day)
            ] == [(earlier_onset, 7)]
    finally:
        spark.stop()
        with connect_postgres(dsn) as conn:
            with conn.cursor() as cur:
                cur.execute(
                    sql.SQL("DROP SCHEMA IF EXISTS {} CASCADE").format(sql.Identifier(schema_name))
                )

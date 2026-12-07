"""Integration tests run with Bundle 1 installed and POSTGRES_TEST_DSN set."""

import os
import sys
from datetime import date, timedelta
from uuid import uuid4

import pytest
from psycopg import sql
from psycopg.conninfo import make_conninfo
from pyspark.sql import SparkSession
from pyspark.sql import functions as F

from news_and_bias.batch.join import serving_columns
from news_and_bias.batch.load import load_batch

postgres = pytest.importorskip("news_and_bias.serving.postgres", reason="Requires Bundle 1 (PR #5)")


def test_atomic_batch_reload_counties_empty_ranges_and_overlapping_cohorts(tmp_path, monkeypatch):
    dsn = os.getenv("POSTGRES_TEST_DSN")
    if not dsn:
        pytest.skip("Set POSTGRES_TEST_DSN to an isolated Postgres instance")
    schema = "batch_test_" + uuid4().hex
    with postgres.connect_postgres(dsn) as conn:
        conn.execute(sql.SQL("CREATE SCHEMA {}").format(sql.Identifier(schema)))
    scoped_dsn = make_conninfo(dsn, options=f"-c search_path={schema}")
    monkeypatch.setenv("PYSPARK_PYTHON", sys.executable)
    spark = SparkSession.builder.master("local[2]").getOrCreate()
    day = date(2025, 7, 5)
    path = str(tmp_path / "curated")
    try:
        with postgres.connect_postgres(scoped_dsn) as conn:
            postgres.initialize_postgres(conn)
        names = spark.createDataFrame(
            [("AL", "01003", "BALDWIN")], "state string, county_fips string, county_name string"
        )
        daily_input = spark.createDataFrame(
            [
                (
                    "AL",
                    "01003",
                    day,
                    "flood",
                    True,
                    1,
                    ["Flash Flood"],
                    100,
                    0,
                    0,
                    0,
                    2,
                    None,
                    1,
                    None,
                    4,
                    12,
                    False,
                )
            ],
            "state string, county_fips string, coverage_date date, hazard string, "
            "within_noaa_window boolean, noaa_event_count long, noaa_event_types array<string>, "
            "property_damage_usd long, crop_damage_usd long, deaths long, injuries long, "
            "observed_article_count long, article_count long, observed_source_count long, "
            "total_article_count long, observed_total_article_count long, "
            "gkg_files_received int, gkg_day_complete boolean",
        )
        daily = serving_columns(daily_input, names, followup=False)
        timeline = serving_columns(
            daily_input.withColumn("event_start_date", F.lit(day)).withColumn("lag_days", F.lit(0)),
            names,
            followup=True,
        )
        assert tuple(daily.columns) == postgres.HISTORICAL_DAILY_COLUMNS
        assert tuple(timeline.columns) == postgres.HISTORICAL_FOLLOWUP_COLUMNS

        def save(daily_df=daily, followup_df=timeline):
            daily_df.write.mode("overwrite").parquet(f"{path}/daily")
            followup_df.write.mode("overwrite").parquet(f"{path}/followup")

        def load():
            return load_batch(spark, path, day, day, dsn=scoped_dsn)

        def read():
            with postgres.connect_postgres(scoped_dsn) as conn:
                return (
                    postgres.read_historical_daily(conn, day, day, geography="all"),
                    postgres.read_historical_followup(conn, day, day, geography="all"),
                )

        # Existing earlier onset shares this coverage date but must survive the new load.
        with postgres.connect_postgres(scoped_dsn) as conn:
            postgres.replace_historical_followup(
                conn,
                [
                    {
                        "state": "AL",
                        "coverage_date": day,
                        "disaster_type": "flood",
                        "event_start_date": day - timedelta(days=1),
                        "coverage_lag_days": 1,
                    }
                ],
            )
        save()
        assert load() == (1, 1)
        assert load() == (1, 1)
        d, f = read()
        assert len(d) == 1 and len(f) == 2
        assert d[0]["county_fips"] == "01003"
        assert d[0]["county_name"] == "BALDWIN"
        assert d[0]["article_count"] is None
        assert d[0]["observed_article_count"] == 2
        assert d[0]["observed_baseline_article_count"] == 4

        # A failure in the second table rolls back the already-replaced daily rows.
        save(
            daily.withColumn("observed_article_count", F.lit(9).cast("long")),
            timeline.withColumn("coverage_lag_days", F.lit(15)),
        )
        with pytest.raises(ValueError, match="lag"):
            load()
        assert read() == (d, f)

        # A now-absent daily row is removed, and the earlier onset remains untouched.
        save(daily.limit(0), timeline.limit(0))
        assert load() == (0, 0)
        d, f = read()
        assert d == [] and len(f) == 1
        assert f[0]["event_start_date"] == day - timedelta(days=1)

        save(daily.withColumn("unexpected", F.lit(1)))
        with pytest.raises(ValueError, match="contract columns"):
            load()
        save(daily.withColumn("coverage_date", F.lit(day + timedelta(days=1))))
        with pytest.raises(ValueError, match="outside"):
            load()
        assert read() == (d, f)
    finally:
        spark.stop()
        with postgres.connect_postgres(dsn) as conn:
            conn.execute(sql.SQL("DROP SCHEMA {} CASCADE").format(sql.Identifier(schema)))

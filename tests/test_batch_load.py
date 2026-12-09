"""Integration tests run with Bundle 1 installed and POSTGRES_TEST_DSN set."""

import os
import sys
from datetime import date, timedelta
from pathlib import Path
from uuid import uuid4

import psycopg
import pytest
from psycopg import sql
from psycopg.conninfo import make_conninfo
from pyspark.sql import SparkSession
from pyspark.sql import functions as F

from news_and_bias.batch.join import serving_columns
from news_and_bias.serving import postgres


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
        # Match the confidence-enabled pipeline as well as the current unscored pipeline.
        daily_input = daily_input.withColumn(
            "high_confidence_article_count", F.lit(None).cast("long")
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

        def load(end_date=day):
            return postgres.load_historical_parquet(
                spark,
                f"{path}/daily",
                f"{path}/followup",
                start_date=day,
                end_date=end_date,
                dsn=scoped_dsn,
            )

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
        with postgres.connect_postgres(scoped_dsn) as conn:
            for view, count in (
                ("historical_daily_state", 0),
                ("historical_daily_county", 1),
                ("historical_followup_state", 1),
                ("historical_followup_county", 1),
            ):
                result = conn.execute(
                    sql.SQL("SELECT count(*) AS n FROM {}").format(sql.Identifier(view))
                ).fetchone()
                assert result["n"] == count

        # A now-empty final day must clear stale rows beyond the input's inferred range.
        last_day = day + timedelta(days=1)
        with postgres.connect_postgres(scoped_dsn) as conn:
            postgres.replace_historical_daily(
                conn, [{"state": "AL", "coverage_date": last_day, "disaster_type": "flood"}]
            )
            postgres.replace_historical_followup(
                conn,
                [
                    {
                        "state": "AL",
                        "coverage_date": last_day,
                        "disaster_type": "flood",
                        "event_start_date": last_day,
                        "coverage_lag_days": 0,
                    }
                ],
            )
        assert load(end_date=last_day) == (1, 1)
        with postgres.connect_postgres(scoped_dsn) as conn:
            assert postgres.read_historical_daily(conn, last_day, last_day, geography="all") == []
            assert (
                postgres.read_historical_followup(conn, last_day, last_day, geography="all") == []
            )
        d, f = read()
        assert len(d) == 1 and len(f) == 2

        # A failure in the second table rolls back the already-replaced daily rows.
        save(
            daily.withColumn("observed_article_count", F.lit(9).cast("long")),
            timeline.withColumn("coverage_lag_days", F.lit(15)),
        )
        with pytest.raises(psycopg.errors.CheckViolation, match="lag_matches_date"):
            load()
        assert read() == (d, f)

        # A now-absent daily row is removed, and the earlier onset remains untouched.
        save(daily.limit(0), timeline.limit(0))
        assert load() == (0, 0)
        d, f = read()
        assert d == [] and len(f) == 1
        assert f[0]["event_start_date"] == day - timedelta(days=1)

        save(daily.withColumn("unexpected", F.lit(1)))
        with pytest.raises(ValueError, match="Unknown historical_daily columns"):
            load()
        save(daily.withColumn("coverage_date", F.lit(day + timedelta(days=1))))
        with pytest.raises(ValueError, match="outside"):
            load()
        assert read() == (d, f)
        # Even valid Parquet part files are not loadable until Spark commits the table.
        Path(f"{path}/followup/_SUCCESS").unlink()
        with pytest.raises(ValueError, match="missing _SUCCESS"):
            load()
        assert read() == (d, f)

        with postgres.connect_postgres(scoped_dsn) as conn:
            for table in ("historical_daily", "historical_followup"):
                state_rows = conn.execute(
                    sql.SQL(
                        "SELECT * FROM {} WHERE geography_level != 'state' "
                        "OR county_fips IS NOT NULL"
                    ).format(sql.Identifier(table + "_state"))
                ).fetchall()
                county_rows = conn.execute(
                    sql.SQL(
                        "SELECT * FROM {} WHERE geography_level != 'county' OR county_fips IS NULL"
                    ).format(sql.Identifier(table + "_county"))
                ).fetchall()
                assert state_rows == county_rows == []
    finally:
        spark.stop()
        with postgres.connect_postgres(dsn) as conn:
            conn.execute(sql.SQL("DROP SCHEMA {} CASCADE").format(sql.Identifier(schema)))

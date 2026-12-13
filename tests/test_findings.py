from datetime import date, timedelta

import pytest
from pyspark.sql import SparkSession

from news_and_bias.batch.findings import (
    archive_calendar,
    bounded_records,
    eligible_followups,
    period_summary,
)


@pytest.fixture(scope="module")
def spark():
    session = (
        SparkSession.builder.master("local[2]")
        .config("spark.sql.shuffle.partitions", 2)
        .getOrCreate()
    )
    yield session
    session.stop()


def test_sparse_hazard_baseline_and_missing_days(spark):
    first = date(2025, 7, 1)
    second, partial = first + timedelta(days=1), first + timedelta(days=2)
    schema = (
        "state string, county_fips string, coverage_date date, disaster_type string, "
        "article_count long, noaa_event_count long, deaths long, injuries long, "
        "property_damage_usd long, crop_damage_usd long, high_confidence_article_count long"
    )
    daily = spark.createDataFrame(
        [
            ("TX", None, first, "flood", 10, 1, 1, 0, 100, 0, 4),
            ("TX", None, second, "heat", 20, 1, 0, 0, 0, 0, 3),
            ("TX", "48265", first, "flood", 999, 1, 99, 0, 100, 0, 50),
            ("TX", None, partial, "flood", None, 2, 4, 0, 200, 0, None),
            ("NY", None, first, "flood", 0, 1, 1, 0, None, None, None),
        ],
        schema,
    )
    baseline = spark.createDataFrame(
        [
            ("TX", first, 100),
            ("TX", second, 200),
            ("TX", partial, 500),
            ("NY", first, 100),
            ("NY", second, 100),
        ],
        "state string, coverage_date date, observed_total_article_count long",
    )
    days = spark.createDataFrame(
        [(first, 96), (second, 96), (partial, 95)], "coverage_date date, gkg_files_received int"
    )
    rows = {
        (r.state, r.disaster_type): r
        for r in period_summary(daily, baseline, days, first, partial).collect()
    }
    tx = rows["TX", "flood"]
    assert tx.article_days == 10
    assert tx.baseline_article_days == 300  # Includes the quiet flood day.
    assert tx.coverage_share == pytest.approx(10 / 300)
    assert tx.high_confidence_share == pytest.approx(4 / 300)
    assert tx.noaa_events == 1 and tx.deaths == 1  # Same dates as news; county excluded.
    assert rows["NY", "flood"].coverage_share == 0
    assert rows["NY", "flood"].high_confidence_share is None
    extra = spark.createDataFrame(
        [("TX", None, second, "flood", 5, 0, None, None, None, None, None)], schema
    )
    mixed = (
        period_summary(daily.union(extra), baseline, days, first, partial)
        .filter("state='TX' AND disaster_type='flood'")
        .first()
    )
    assert mixed.high_confidence_share is None  # Never compare partially scored periods.


def test_followups_require_every_lag_and_positive_baselines(spark):
    day = date(2025, 7, 1)
    rows = []
    for state in ("TX", "NY", "CA", "FL"):
        for lag in range(15):
            rows.append(
                (
                    state,
                    None,
                    "flood",
                    day,
                    lag if state != "CA" or lag != 14 else 0,
                    not (state == "NY" and lag == 14),
                    5,
                    0 if state == "FL" else 100,
                )
            )
    frame = spark.createDataFrame(
        rows,
        "state string, county_fips string, disaster_type string, event_start_date date, "
        "coverage_lag_days int, gkg_day_complete boolean, article_count long, "
        "baseline_article_count long",
    )
    valid = eligible_followups(frame, day, day).collect()
    assert len(valid) == 15 and {r.state for r in valid} == {"TX"}


def test_report_export_refuses_unbounded_table(spark):
    with pytest.raises(ValueError, match="exceeds 1"):
        bounded_records(spark.range(2), limit=1)


def test_archive_calendar_includes_entirely_missing_dates(spark):
    day = date(2025, 7, 1)
    days = spark.createDataFrame(
        [(day + timedelta(days=1), 87), (day + timedelta(days=2), 96)],
        "coverage_date date, gkg_files_received int",
    )
    rows = archive_calendar(days, day, day + timedelta(days=2)).collect()
    assert [(r.coverage_date, r.gkg_files_received) for r in rows] == [
        (day, 0),
        (day + timedelta(days=1), 87),
        (day + timedelta(days=2), 96),
    ]

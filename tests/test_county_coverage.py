import sys
from datetime import date, timedelta

import pytest
from pyspark.sql import SparkSession
from pyspark.sql import functions as F

from news_and_bias.batch.clean import daily_news_baseline
from news_and_bias.batch.join import (
    aggregate_disaster_news,
    aggregate_noaa,
    baseline_columns,
    daily_coverage,
    expand_event_days,
    followup_coverage,
    serving_columns,
    write_coverage_outputs,
)


def test_county_matching_and_state_fallback(monkeypatch, tmp_path):
    monkeypatch.setenv("PYSPARK_PYTHON", sys.executable)
    spark = (
        SparkSession.builder.master("local[2]")
        .config("spark.sql.shuffle.partitions", 2)
        .getOrCreate()
    )
    day = date(2025, 7, 5)
    try:
        events = spark.createDataFrame(
            [
                (1, "TX", day, "Flash Flood", "C", "48001", "ANDERSON", 100, 0, 1, 0),
                (2, "TX", day, "Flash Flood", "C", "48003", "ANDREWS", 200, 0, 0, 0),
                (3, "TX", day, "Flash Flood", "Z", None, "ZONE", 300, 0, 0, 0),
                (4, "TX", day, "Flash Flood", "M", None, "MARINE", 900, 0, 9, 0),
            ],
            "event_id long, state string, coverage_date date, event_type string, cz_type string, "
            "county_fips string, cz_name string, property_damage_usd long, crop_damage_usd long, "
            "deaths int, injuries int",
        )
        flood = ["NATURAL_DISASTER_FLOOD"]
        articles = spark.createDataFrame(
            [
                ("TX", day, "a", "outlet", flood, ["48001", "48001"]),
                ("TX", day, "a", "outlet", flood, ["48001"]),
                ("TX", day, "b", "outlet", [], ["48001"]),
                ("TX", day, "state-only", "outlet", flood, []),
                ("TX", day, "unmatched", "outlet", flood, ["48005"]),
                ("TX", day + timedelta(days=14), "late", "outlet", flood, ["48001"]),
                ("TX", day + timedelta(days=15), "too-late", "outlet", flood, ["48001"]),
            ],
            "state string, coverage_date date, article_url string, source_domain string, "
            "disaster_themes array<string>, county_fips_codes array<string>",
        )
        archives = spark.createDataFrame(
            [(day, 96), (day + timedelta(days=14), 12)],
            "coverage_date date, gkg_files_received int",
        )
        names = events.filter("county_fips IS NOT NULL").select(
            "state", "county_fips", F.col("cz_name").alias("county_name")
        )
        daily_outputs, timelines, baselines = [], [], []
        for county in (False, True):
            noaa = aggregate_noaa(events, county=county)
            news = aggregate_disaster_news(articles, county=county)
            baseline = daily_news_baseline(articles, county=county)
            windows = expand_event_days(noaa)
            daily = daily_coverage(
                noaa, news.filter(F.col("coverage_date") == day), baseline, archives, windows
            )
            stored = serving_columns(daily, names, followup=False)
            timeline = serving_columns(
                followup_coverage(windows, news, baseline, archives), names, followup=True
            )
            daily_outputs.append(stored)
            timelines.append(timeline)
            baselines.append(baseline_columns(baseline, archives))
            rows = {r.county_fips: r for r in stored.collect()}
            if not county:
                assert len(rows) == 1
                assert rows[None].noaa_event_count == 3
                assert rows[None].article_count == 3
                assert rows[None].baseline_article_count == 4
                assert rows[None].county_name is None
                assert rows[None].deaths == 1  # Marine deaths do not enter land coverage.
                continue
            assert set(rows) == {"48001", "48003", "48005"}
            assert rows["48001"].article_count == 1
            assert rows["48001"].baseline_article_count == 2
            assert rows["48001"].county_name == "ANDERSON"
            assert rows["48003"].article_count == 0  # No cross-county or state-only credit.
            assert rows["48005"].noaa_event_count == 0
            assert not rows["48005"].within_noaa_window
            assert rows["48005"].noaa_event_types == []
            assert rows["48005"].county_name is None
            lags = {(r.county_fips, r.coverage_lag_days): r for r in timeline.collect()}
            assert len(lags) == 30
            assert lags["48001", 14].observed_article_count == 1
            assert lags["48001", 14].article_count is None  # Partial feed, not complete.
            assert lags["48001", 1].observed_article_count is None  # No files, not zero.
            assert "hazard" not in stored.columns
            assert "coverage_share" not in stored.columns
            assert "within_noaa_window" not in timeline.columns
        output = str(tmp_path / "run-example")
        write_coverage_outputs(daily_outputs, timelines, output, baselines)
        assert spark.read.parquet(f"{output}/daily").count() == 4
        state_baseline = (
            spark.read.parquet(f"{output}/baseline")
            .filter("county_fips IS NULL AND coverage_date = DATE '2025-07-05'")
            .collect()
        )
        assert [(r.state, r.baseline_article_count) for r in state_baseline] == [("TX", 4)]
        assert state_baseline[0].gkg_day_complete
        assert spark.read.parquet(f"{output}/followup").count() == 45
        assert (tmp_path / "run-example/daily/_SUCCESS").exists()
        assert (tmp_path / "run-example/followup/_SUCCESS").exists()
        with pytest.raises(Exception, match="PATH_ALREADY_EXISTS"):
            write_coverage_outputs(daily_outputs, timelines, output)
    finally:
        spark.stop()

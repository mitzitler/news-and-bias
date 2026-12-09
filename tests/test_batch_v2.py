import sys
from datetime import date, timedelta

from pyspark.sql import SparkSession
from pyspark.sql import functions as F

from news_and_bias.batch.clean import daily_news_baseline
from news_and_bias.batch.join import (
    aggregate_disaster_news,
    aggregate_noaa,
    daily_coverage,
    expand_event_days,
    followup_coverage,
)
from news_and_bias.hazards import NOAA_HAZARDS, gkg_hazards


def test_hazard_crosswalk_preserves_unmatched_sources():
    assert NOAA_HAZARDS["flash flood"] == "flood"
    assert NOAA_HAZARDS["winter storm"] == "winter_storm"
    assert NOAA_HAZARDS["volcanic ash"] == "volcano"
    assert NOAA_HAZARDS["volcanic ashfall"] == "volcano"
    assert gkg_hazards(["NATURAL_DISASTER_CYCLONES"]) == ["tropical_storm"]
    assert gkg_hazards(["NATURAL_DISASTER_ERUPTION"]) == ["volcano"]
    assert gkg_hazards(["NATURAL_DISASTER_TREMORS"]) == ["earthquake"]
    assert gkg_hazards(
        ["NATURAL_DISASTER_FLASH_FLOODS", "NATURAL_DISASTER_FLOODED", "NATURAL_DISASTER_TORNADOES"]
    ) == ["flood", "tornado"]
    assert gkg_hazards(["NATURAL_DISASTER_WATER_LEVEL"]) == ["unmapped_gdelt"]


def test_state_news_baseline_and_followup_windows(monkeypatch):
    monkeypatch.setenv("PYSPARK_PYTHON", sys.executable)
    spark = (
        SparkSession.builder.master("local[2]")
        .config("spark.sql.shuffle.partitions", 2)
        .config("spark.ui.enabled", "false")
        .getOrCreate()
    )
    onset = date(2025, 7, 5)
    next_day, day_14, day_15 = (onset + timedelta(days=n) for n in (1, 14, 15))
    flood = ["NATURAL_DISASTER_FLOODS"]
    try:
        noaa = aggregate_noaa(
            spark.createDataFrame(
                [
                    (1, "TX", onset, "Flash Flood", 500, None, 1, 0),
                    (2, "NV", onset, "Wildfire", 200, 0, 0, 1),
                ],
                "event_id long, state string, coverage_date date, event_type string, "
                "property_damage_usd long, crop_damage_usd long, deaths int, injuries int",
            )
        )
        articles = spark.createDataFrame(
            [
                ("TX", onset, "https://a.test/flood", "a.test", flood),
                (
                    "TX",
                    onset,
                    "https://a.test/flood",
                    "a.test",
                    [*flood, "NATURAL_DISASTER_FLOODED"],
                ),
                ("TX", onset, "https://a.test/other", "a.test", []),
                ("TX", next_day, "https://b.test/flood", "b.test", flood),
                ("TX", day_14, "https://c.test/flood", "c.test", flood),
                ("TX", day_15, "https://d.test/flood", "d.test", flood),
                ("CA", onset, "https://a.test/wildfire", "a.test", ["NATURAL_DISASTER_WILDFIRE"]),
            ],
            "state string, coverage_date date, article_url string, source_domain string, "
            "disaster_themes array<string>",
        )
        news = aggregate_disaster_news(articles).cache()
        baseline = daily_news_baseline(articles).cache()
        archive_days = spark.createDataFrame(
            [(onset, 96), (next_day, 12), (day_14, 96), (day_15, 96)],
            "coverage_date date, gkg_files_received long",
        )
        event_days = expand_event_days(noaa).cache()
        daily = {
            (row.state, row.coverage_date): row
            for row in daily_coverage(noaa, news, baseline, archive_days, event_days).collect()
        }
        assert daily["TX", onset].article_count == 1
        assert daily["TX", onset].total_article_count == 2
        assert daily["TX", onset].coverage_share == 0.5
        assert daily["TX", next_day].within_noaa_window is True
        assert daily["TX", day_15].within_noaa_window is False
        assert daily["CA", onset].noaa_event_count == 0
        assert daily["CA", onset].within_noaa_window is False
        assert daily["NV", onset].article_count == 0
        assert daily["NV", onset].coverage_share is None

        timeline = {
            row.lag_days: row
            for row in followup_coverage(event_days, news, baseline, archive_days)
            .where(F.col("state") == "TX")
            .collect()
        }
        assert set(timeline) == set(range(15))
        assert timeline[1].observed_article_count == 1
        assert timeline[1].article_count is None
        assert timeline[1].coverage_share is None
        assert timeline[2].observed_article_count is None
        assert timeline[14].article_count == 1
    finally:
        spark.stop()

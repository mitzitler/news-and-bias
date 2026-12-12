import sys
from datetime import date

from pyspark.sql import SparkSession

from news_and_bias.batch.clean import daily_news_baseline
from news_and_bias.batch.join import (
    aggregate_disaster_news,
    aggregate_noaa,
    daily_coverage,
    expand_event_days,
)
from news_and_bias.tag_confidence import HIGH_CONFIDENCE, TAG_SCORES, high_confidence_hazards


def tags(*names):
    return [f"NATURAL_DISASTER_{name}" for name in names]


def test_scores_come_from_the_audit():
    assert TAG_SCORES["ICE"] < 0.3
    assert TAG_SCORES["FLOODS"] >= HIGH_CONFIDENCE
    assert all(0 <= score <= 1 for score in TAG_SCORES.values())


def test_high_confidence_needs_a_confident_tag_for_that_hazard():
    assert high_confidence_hazards(tags("FLOODS", "TORNADO")) == ["flood", "tornado"]
    # FLOODED (0.55) is too noisy on its own
    assert high_confidence_hazards(tags("FLOODED")) == []
    assert high_confidence_hazards(tags("FLOODED", "FLOODS")) == ["flood"]
    # ICE is mostly immigration news; EXTREME_WEATHER is reliable but unmapped
    assert high_confidence_hazards(tags("ICE")) == []
    assert high_confidence_hazards(tags("EXTREME_WEATHER")) == ["unmapped_gdelt"]
    # unscored tags never count as confident
    assert high_confidence_hazards(tags("NOT_IN_THE_AUDIT")) == []
    # a confident unmapped tag doesn't make a flood article confident about something else
    assert high_confidence_hazards(tags("FLOODED", "EXTREME_WEATHER")) == []
    # scores are per tag, so tags remapped in hazards.py count for their new hazard
    assert high_confidence_hazards(tags("SEVERE_WEATHER")) == ["severe_storm"]


def test_high_confidence_count_is_a_subset_of_observed(monkeypatch):
    monkeypatch.setenv("PYSPARK_PYTHON", sys.executable)
    spark = (
        SparkSession.builder.master("local[2]")
        .config("spark.sql.shuffle.partitions", 2)
        .config("spark.ui.enabled", "false")
        .getOrCreate()
    )
    day = date(2025, 7, 5)
    try:
        articles = spark.createDataFrame(
            [
                ("TX", day, "https://a.test/1", "a.test", tags("FLOODED")),
                # the same article in a second row with a confident tag counts once, as confident
                ("TX", day, "https://a.test/1", "a.test", tags("FLOODS")),
                ("TX", day, "https://a.test/2", "a.test", tags("FLOODED", "FLOODS")),
                ("TX", day, "https://b.test/3", "b.test", tags("FLOODED")),
                ("TX", day, "https://b.test/4", "b.test", tags("ICE")),
                ("TX", day, "https://b.test/5", "b.test", tags("EXTREME_WEATHER")),
                ("TX", day, "https://b.test/6", "b.test", tags("CHILL")),
            ],
            "state string, coverage_date date, article_url string, source_domain string, "
            "disaster_themes array<string>",
        )
        news = {row.hazard: row for row in aggregate_disaster_news(articles).collect()}
        assert news["flood"].observed_article_count == 3
        assert news["flood"].high_confidence_article_count == 2
        # ICE is ignored entirely; CHILL is unmapped but scores 0.3
        assert news["unmapped_gdelt"].observed_article_count == 2
        assert news["unmapped_gdelt"].high_confidence_article_count == 1

        noaa = aggregate_noaa(
            spark.createDataFrame(
                [(1, "NV", day, "Wildfire", 200, 0, 0, 1)],
                "event_id long, state string, coverage_date date, event_type string, "
                "property_damage_usd long, crop_damage_usd long, deaths int, injuries int",
            )
        )
        archive_days = spark.createDataFrame(
            [(day, 96)], "coverage_date date, gkg_files_received long"
        )
        daily = {
            (row.state, row.hazard): row
            for row in daily_coverage(
                noaa,
                aggregate_disaster_news(articles),
                daily_news_baseline(articles),
                archive_days,
                expand_event_days(noaa),
            ).collect()
        }
        assert daily["TX", "flood"].high_confidence_article_count == 2
        # a NOAA event with no news on a day with files gets 0, like the other counts
        assert daily["NV", "wildfire"].high_confidence_article_count == 0
    finally:
        spark.stop()

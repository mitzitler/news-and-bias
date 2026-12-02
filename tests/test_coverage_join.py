import sys
from datetime import date

from pyspark.sql import SparkSession

from news_and_bias.batch.join import summarize_coverage


def test_coverage_join_distinguishes_true_zero_from_missing_data(monkeypatch):
    monkeypatch.setenv("PYSPARK_PYTHON", sys.executable)
    spark = (
        SparkSession.builder.master("local[2]")
        .config("spark.sql.shuffle.partitions", 2)
        .config("spark.ui.enabled", "false")
        .getOrCreate()
    )
    complete, partial, missing = (date(2025, 7, day) for day in (5, 6, 7))
    try:
        noaa = spark.createDataFrame(
            [
                (1, "TX", complete, 500, None, 1, 0),
                (1, "TX", complete, 500, None, 1, 0),
                (2, "NV", complete, 0, None, 0, 0),
                (3, "TX", partial, 0, None, 0, 0),
                (4, "TX", missing, 0, None, 0, 0),
            ],
            "event_id long, state string, coverage_date date, property_damage_usd long, "
            "crop_damage_usd long, deaths int, injuries int",
        )
        gdelt = spark.createDataFrame(
            [
                ("TX", complete, "https://a.test/story", "a.test"),
                ("TX", complete, "https://a.test/story", "a.test"),
                ("TX", complete, "https://a.test/other", "a.test"),
                ("TX", partial, "https://b.test/story", "b.test"),
            ],
            "state string, coverage_date date, article_url string, source_domain string",
        )
        archive_days = spark.createDataFrame(
            [(complete, 96), (partial, 12)], "coverage_date date, gkg_files_received long"
        )
        rows = {
            (row.state, row.coverage_date): row
            for row in summarize_coverage(noaa, gdelt, archive_days).collect()
        }
        assert len(rows) == 4
        assert rows["TX", complete].noaa_flood_records == 1
        assert rows["TX", complete].property_damage_usd == 500
        assert rows["TX", complete].crop_damage_usd is None
        assert rows["TX", complete].article_count == 2
        assert rows["TX", complete].observed_source_count == 1
        assert rows["NV", complete].article_count == 0
        assert rows["TX", partial].observed_article_count == 1
        assert rows["TX", partial].article_count is None
        assert rows["TX", missing].observed_article_count is None
    finally:
        spark.stop()

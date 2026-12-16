import math
from datetime import date

import pytest
from pyspark.sql import SparkSession
from pyspark.sql import functions as F

from news_and_bias.batch import model_report
from news_and_bias.batch.model_report import bounded_records, grouped_errors, prediction_bins
from news_and_bias.batch.train import split_by_date


@pytest.fixture(scope="module")
def spark():
    session = (
        SparkSession.builder.master("local[2]")
        .appName("Model report tests")
        .config("spark.ui.enabled", "false")
        .config("spark.sql.shuffle.partitions", "2")
        .getOrCreate()
    )
    yield session
    session.stop()


def test_errors_match_hand_computed_fixture(spark):
    rows = spark.createDataFrame(
        [("flood", 0.0, 1.0, 10), ("flood", 4.0, 2.0, 20)],
        "disaster_type string, label double, prediction double, baseline_article_count int",
    )
    result = grouped_errors(rows, "disaster_type", 0.2).first()
    assert result.rows == 2
    assert result.observed_mean == 2
    assert result.predicted_mean == 1.5
    assert result.rmse == pytest.approx(math.sqrt(2.5))
    assert result.comparator_rmse == pytest.approx(math.sqrt(2))
    assert result.mae == 1.5


def test_bins_cover_exact_boundaries_and_collection_is_bounded(spark):
    rows = spark.createDataFrame([(x,) for x in [0.0, 1.0, 5.0, 20.0, 100.0]], ["prediction"])
    bins = prediction_bins(rows).orderBy("prediction")
    assert [r.prediction_bin[:2] for r in bins.collect()] == ["01", "02", "03", "04", "05"]
    assert len(bounded_records(rows, 5)) == 5
    with pytest.raises(ValueError, match="exceeds"):
        bounded_records(rows, 4)


def test_holdout_contains_only_later_dates(spark):
    rows = spark.createDataFrame(
        [(date(2025, 7, d), float(d)) for d in range(1, 11)],
        "coverage_date date, label double",
    )
    train, test, boundary = split_by_date(rows, 3)
    assert boundary == date(2025, 7, 8)
    assert train.count() == 7
    assert test.count() == 3
    assert train.select("coverage_date").intersect(test.select("coverage_date")).count() == 0


def test_report_fits_model_and_comparator_without_holdout_labels(spark, monkeypatch):
    daily = spark.createDataFrame(
        [
            (date(2025, 7, d), None, "flood", count, 100)
            for d, count in [(1, 1), (2, 2), (3, 3), (4, 9999)]
        ],
        "coverage_date date, county_fips string, disaster_type string, "
        "article_count int, baseline_article_count int",
    )

    class Pipeline:
        def fit(self, rows):
            assert sorted(r.label for r in rows.select("label").collect()) == [1, 2, 3]
            return self

        def transform(self, rows):
            return rows.withColumn("prediction", F.lit(2.0))

    monkeypatch.setattr(model_report, "build_pipeline", lambda **kwargs: Pipeline())
    result = model_report.report_target(daily, "article_count", holdout_days=1)
    assert result["training"]["rows"] == 3
    assert result["holdout"]["rows"] == 1
    assert result["comparator_training_rate"] == pytest.approx(0.02)
    assert result["metrics"]["rmse"] == 9997
    assert result["metrics"]["naive_rmse"] == 9997

"""Reproduce held-out model diagnostics without using the full-data refitted model.

Only bounded aggregate tables are collected to the driver. The model and comparator
are both fitted before the held-out date window; neither sees its labels during fitting.
"""

import json
from argparse import ArgumentParser
from pathlib import Path

from pyspark.sql import DataFrame, SparkSession
from pyspark.sql import functions as F

from news_and_bias.batch.train import (
    TARGETS,
    baseline_rate,
    build_pipeline,
    evaluate,
    numeric_features,
    read_daily,
    split_by_date,
    training_rows,
)
from news_and_bias.population import add_population, population_frame, read_population


def grouped_errors(scored: DataFrame, group: str, naive_rate: float) -> DataFrame:
    """Summarize counts and errors within a date, hazard, or fixed prediction bin."""
    naive = F.col("baseline_article_count") * F.lit(naive_rate)
    return scored.groupBy(group).agg(
        F.count("*").alias("rows"),
        F.avg("label").alias("observed_mean"),
        F.avg("prediction").alias("predicted_mean"),
        F.avg(naive).alias("comparator_mean"),
        F.sqrt(F.avg((F.col("prediction") - F.col("label")) ** 2)).alias("rmse"),
        F.sqrt(F.avg((naive - F.col("label")) ** 2)).alias("comparator_rmse"),
        F.avg(F.abs(F.col("prediction") - F.col("label"))).alias("mae"),
    )


def prediction_bins(scored: DataFrame) -> DataFrame:
    """Fixed bins avoid sorting every observation into driver-side quantiles."""
    return scored.withColumn(
        "prediction_bin",
        F.when(F.col("prediction") < 1, "01: <1")
        .when(F.col("prediction") < 5, "02: 1–<5")
        .when(F.col("prediction") < 20, "03: 5–<20")
        .when(F.col("prediction") < 100, "04: 20–<100")
        .otherwise("05: >=100"),
    )


def bounded_records(frame: DataFrame, limit: int = 5000) -> list[dict]:
    rows = frame.limit(limit + 1).collect()
    if len(rows) > limit:
        raise ValueError(f"Report exceeds {limit} aggregate rows; narrow the input window")
    return [row.asDict() for row in rows]


def window_stats(rows: DataFrame) -> dict:
    return (
        rows.agg(
            F.count("*").alias("rows"),
            F.min("coverage_date").alias("first_date"),
            F.max("coverage_date").alias("last_date"),
            F.countDistinct("coverage_date").alias("dates"),
        )
        .first()
        .asDict()
    )


def report_target(daily: DataFrame, target: str, holdout_days: int = 7) -> dict:
    rows = training_rows(daily, target).cache()
    scored = None
    try:
        train, test, first_test = split_by_date(rows, holdout_days)
        if first_test is None:
            raise ValueError("Not enough dates for a distinct training and holdout window")
        rate = baseline_rate(train)
        model = build_pipeline(numeric=numeric_features("population" in daily.columns)).fit(train)
        scored = model.transform(test).cache()
        result = {
            "target": target,
            "training": window_stats(train),
            "holdout": window_stats(test),
            "comparator_training_rate": rate,
            "metrics": evaluate(scored, naive_rate=rate),
        }
        for name, frame, group in (
            ("daily", scored, "coverage_date"),
            ("hazards", scored, "disaster_type"),
            ("calibration", prediction_bins(scored), "prediction_bin"),
        ):
            result[name] = bounded_records(grouped_errors(frame, group, rate).orderBy(group))
        return result
    finally:
        if scored is not None:
            scored.unpersist()
        rows.unpersist()


def main() -> None:
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, nargs="+", help="Complete batch run folders")
    parser.add_argument("--population", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path, help="New local JSON file")
    parser.add_argument("--holdout-days", type=int, default=7)
    args = parser.parse_args()
    if args.holdout_days < 1:
        parser.error("--holdout-days must be positive")
    if args.output.exists():
        parser.error("Output already exists; choose a new filename")
    spark = (
        SparkSession.builder.appName("Held-out coverage model report")
        .config("spark.sql.session.timeZone", "UTC")
        .getOrCreate()
    )
    daily = None
    try:
        daily = add_population(
            read_daily(spark, args.input),
            population_frame(spark, read_population(args.population)),
        ).cache()
        results = {
            "inputs": args.input,
            "population_file": str(args.population),
            "categorical_features": ["disaster_type"],
            "numeric_features": list(numeric_features(True)),
            "interpretation": "Retrospective conditional coverage; not a future forecast",
            "targets": [report_target(daily, target, args.holdout_days) for target in TARGETS],
        }
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("x") as output:
            json.dump(results, output, indent=2, default=str, allow_nan=False)
            output.write("\n")
        print(f"Held-out diagnostics saved to {args.output}")
    finally:
        if daily is not None:
            daily.unpersist()
        spark.stop()


if __name__ == "__main__":
    main()

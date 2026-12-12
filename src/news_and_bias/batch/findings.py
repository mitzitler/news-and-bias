"""Distributed, completeness-aware summaries for the historical findings notebook."""

import argparse
import json
from datetime import date, timedelta
from pathlib import Path

from pyspark.sql import DataFrame, SparkSession
from pyspark.sql import functions as F

from news_and_bias.config import FOLLOWUP_DAYS


def complete_dates(days: DataFrame, start: date, end: date) -> DataFrame:
    return (
        days.filter(
            F.col("coverage_date").between(start, end) & (F.col("gkg_files_received") == 96)
        )
        .select("coverage_date")
        .distinct()
    )


def archive_calendar(days: DataFrame, start: date, end: date) -> DataFrame:
    """Include wholly absent dates, which are not present in archive_counts output."""
    calendar = days.sparkSession.range((end - start).days + 1).select(
        F.date_add(F.lit(start), F.col("id").cast("int")).alias("coverage_date")
    )
    return (
        calendar.join(days, "coverage_date", "left")
        .fillna(0, subset=["gkg_files_received"])
        .orderBy("coverage_date")
    )


def period_summary(
    daily: DataFrame, baseline: DataFrame, days: DataFrame, start: date, end: date
) -> DataFrame:
    """Compare state/hazard article-days against ALL baseline days in the same scope.

    County rows overlap state totals and are excluded. Incomplete archive dates are
    excluded from both coverage and NOAA impact, never treated as zero coverage.
    """
    complete = complete_dates(days, start, end)
    rows = daily.filter(F.col("county_fips").isNull()).join(complete, "coverage_date")
    # The baseline is independent of sparse hazard rows. Never sum it across hazards.
    denominator = (
        baseline.join(complete, "coverage_date")
        .groupBy("state")
        .agg(
            F.sum("observed_total_article_count").alias("baseline_article_days"),
            F.countDistinct("coverage_date").alias("baseline_days_with_news"),
        )
    )
    totals = rows.groupBy("state", "disaster_type").agg(
        F.sum("article_count").alias("article_days"),
        F.sum("noaa_event_count").alias("noaa_events"),
        F.sum("deaths").alias("deaths"),
        F.sum("injuries").alias("injuries"),
        F.sum("property_damage_usd").alias("property_damage_usd"),
        F.sum("crop_damage_usd").alias("crop_damage_usd"),
        F.sum("high_confidence_article_count").alias("high_confidence_article_days"),
        F.sum(F.when(F.col("high_confidence_article_count").isNull(), 1).otherwise(0)).alias(
            "unscored_rows"
        ),
        F.sum(F.when(F.col("article_count").isNull(), 1).otherwise(0)).alias("missing_count_rows"),
    )
    result = totals.join(denominator, "state", "left")
    usable = (F.col("baseline_article_days") > 0) & (F.col("missing_count_rows") == 0)
    return (
        result.withColumn(
            "coverage_share", F.when(usable, F.col("article_days") / F.col("baseline_article_days"))
        )
        .withColumn(
            "high_confidence_share",
            F.when(
                usable & (F.col("unscored_rows") == 0),
                F.col("high_confidence_article_days") / F.col("baseline_article_days"),
            ),
        )
        .orderBy("disaster_type", "state")
    )


def eligible_followups(followup: DataFrame, start: date, end: date) -> DataFrame:
    """Keep complete 15-day state/hazard onset cohorts, with a positive baseline each day."""
    rows = followup.filter(
        F.col("county_fips").isNull() & F.col("event_start_date").between(start, end)
    )
    keys = ["state", "disaster_type", "event_start_date"]
    usable = (
        F.col("gkg_day_complete")
        & F.col("article_count").isNotNull()
        & (F.col("baseline_article_count") > 0)
    )
    groups = rows.groupBy(*keys).agg(
        F.count("*").alias("rows"),
        F.countDistinct("coverage_lag_days").alias("lags"),
        F.min("coverage_lag_days").alias("first_lag"),
        F.max("coverage_lag_days").alias("last_lag"),
        F.sum(F.when(usable, 1).otherwise(0)).alias("usable_days"),
    )
    valid = groups.filter(
        (F.col("rows") == FOLLOWUP_DAYS + 1)
        & (F.col("lags") == FOLLOWUP_DAYS + 1)
        & (F.col("usable_days") == FOLLOWUP_DAYS + 1)
        & (F.col("first_lag") == 0)
        & (F.col("last_lag") == FOLLOWUP_DAYS)
    ).select(*keys)
    return rows.join(valid, keys)


def bounded_records(frame: DataFrame, limit: int = 5000) -> list[dict]:
    """Only export small, already aggregated tables to the notebook."""
    rows = frame.limit(limit + 1).toJSON().collect()
    if len(rows) > limit:
        raise ValueError(f"Report table exceeds {limit} rows; aggregate it before export")
    return [json.loads(row) for row in rows]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, help="Committed run directory")
    parser.add_argument(
        "--clean-root", required=True, help="Directory holding clean Parquet tables"
    )
    parser.add_argument("--start", required=True, type=date.fromisoformat)
    parser.add_argument("--end", required=True, type=date.fromisoformat)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if args.start > args.end:
        parser.error("--start must not be after --end")
    spark = (
        SparkSession.builder.appName("Coverage scale findings")
        .config("spark.sql.session.timeZone", "UTC")
        .getOrCreate()
    )
    try:
        for table in ("daily", "followup"):
            marker = spark._jvm.org.apache.hadoop.fs.Path(f"{args.input}/{table}/_SUCCESS")
            filesystem = marker.getFileSystem(spark._jsc.hadoopConfiguration())
            if not filesystem.exists(marker):
                raise ValueError(f"Incomplete {table} output: missing _SUCCESS")
        daily = spark.read.parquet(f"{args.input}/daily")
        followup = spark.read.parquet(f"{args.input}/followup")
        baseline = spark.read.parquet(f"{args.clean_root}/gdelt_baseline")
        days = spark.read.parquet(f"{args.clean_root}/gdelt_days")
        articles = spark.read.parquet(f"{args.clean_root}/gdelt_disasters")
        quality = spark.read.parquet(f"{args.clean_root}/noaa_quality")
        period = period_summary(daily, baseline, days, args.start, args.end).cache()
        complete = complete_dates(days, args.start, args.end)
        eligible = eligible_followups(followup, args.start, args.end).cache()
        keys = ["state", "disaster_type", "event_start_date"]
        state_followup = followup.filter(
            F.col("county_fips").isNull() & F.col("event_start_date").between(args.start, args.end)
        )
        for table, frame, temporal in (
            ("daily", daily, ["coverage_date"]),
            ("followup", followup, ["event_start_date", "coverage_date"]),
        ):
            key = ["state", "county_fips", "disaster_type", *temporal]
            if frame.groupBy(*key).count().filter("count > 1").limit(1).count():
                raise ValueError(f"Duplicate {table} keys")
            selection_date = "coverage_date" if table == "daily" else "event_start_date"
            if frame.filter(~F.col(selection_date).between(args.start, args.end)).limit(1).count():
                raise ValueError(f"{table} contains rows outside the requested selection")
            if (
                frame.filter(~F.col("gkg_day_complete") & F.col("article_count").isNotNull())
                .limit(1)
                .count()
            ):
                raise ValueError(f"{table} has complete news counts on an incomplete archive date")
        # Repeated/overlapping cohorts are not independent disasters or unique article totals.
        curves = (
            eligible.withColumn("share", F.col("article_count") / F.col("baseline_article_count"))
            .groupBy("disaster_type", "coverage_lag_days")
            .agg(
                F.count("*").alias("cohort_count"),
                F.avg("share").alias("mean_state_cohort_share"),
                F.percentile_approx("share", 0.5, 10000).alias("median_state_cohort_share"),
            )
            .orderBy("disaster_type", "coverage_lag_days")
        )
        quality_counts = (
            quality.withColumn(
                "quality_category",
                F.when(
                    F.exists(
                        "quality_issues", lambda x: x.startswith("Unsupported or missing STATE:")
                    ),
                    "out_of_scope",
                )
                .when(F.col("rejected"), "parse_failure")
                .otherwise("geography_warning"),
            )
            .groupBy("quality_category")
            .count()
        )
        summary = {
            "start": str(args.start),
            "end": str(args.end),
            "followup_end": str(args.end + timedelta(days=FOLLOWUP_DAYS)),
            "selected_days": (args.end - args.start).days + 1,
            "complete_selected_days": complete.count(),
            "daily_rows": daily.count(),
            "followup_rows": followup.count(),
            "state_daily_rows": daily.filter(F.col("county_fips").isNull()).count(),
            "all_state_onset_cohorts": state_followup.select(*keys).distinct().count(),
            "complete_state_onset_cohorts": eligible.select(*keys).distinct().count(),
            "distinct_disaster_urls_selected": articles.filter(
                F.col("coverage_date").between(args.start, args.end)
            )
            .select("article_url")
            .distinct()
            .count(),
            "run_name": args.input.rstrip("/").rsplit("/", 1)[-1],
            "period_definition": (
                "All-tag state/hazard article-day counts on globally complete dates; "
                "independent full state-day baseline; NOAA impact restricted to those same dates"
            ),
            "quality_scope": "Entire loaded NOAA year, not only selected dates",
            "quality_counts": bounded_records(quality_counts),
            "spark_version": spark.version,
            "confidence_available": period.filter(F.col("high_confidence_share").isNotNull())
            .limit(1)
            .count()
            > 0,
            "validation": (
                "Both _SUCCESS markers present; unique keys; selected range; "
                "missing-count semantics"
            ),
        }
        args.output.mkdir(parents=True, exist_ok=False)
        for name, value in {
            "summary": summary,
            "state_hazard": bounded_records(period),
            "followup_curves": bounded_records(curves),
            "archive_days": bounded_records(
                archive_calendar(days, args.start, args.end + timedelta(days=FOLLOWUP_DAYS))
            ),
        }.items():
            (args.output / f"{name}.json").write_text(json.dumps(value, indent=2) + "\n")
        eligible.unpersist()
        period.unpersist()
        print(json.dumps(summary, indent=2))
    finally:
        spark.stop()


if __name__ == "__main__":
    main()

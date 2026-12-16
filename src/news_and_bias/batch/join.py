"""Compare NOAA events with daily and follow-up news coverage."""

import os
import re
import sys
from argparse import ArgumentTypeError
from datetime import timedelta
from uuid import uuid4

from pyspark.sql import DataFrame, SparkSession
from pyspark.sql import functions as F
from pyspark.sql import types as T

from news_and_bias.batch.clean import county_articles
from news_and_bias.config import FOLLOWUP_DAYS, data_root, date_range_parser, parse_date_range
from news_and_bias.hazards import NOAA_HAZARDS, gkg_hazards
from news_and_bias.tag_confidence import high_confidence_hazards

KEYS = ["state", "coverage_date"]
HAZARD_KEYS = [*KEYS, "hazard"]
SLOTS_PER_DAY = 96


def summarize_coverage(noaa: DataFrame, gdelt: DataFrame, archive_days: DataFrame) -> DataFrame:
    floods = (
        noaa.dropDuplicates(["event_id"])
        .groupBy(*KEYS)
        .agg(
            F.count("event_id").alias("noaa_flood_records"),
            F.sum("property_damage_usd").alias("property_damage_usd"),
            F.sum("crop_damage_usd").alias("crop_damage_usd"),
            F.sum("deaths").alias("deaths"),
            F.sum("injuries").alias("injuries"),
        )
    )
    news = gdelt.groupBy(*KEYS).agg(
        F.count_distinct("article_url").alias("observed_article_count"),
        F.count_distinct("source_domain").alias("observed_source_count"),
    )
    observed = (
        floods.join(news, KEYS, "left")
        .join(archive_days, "coverage_date", "left")
        .fillna(0, subset=["gkg_files_received"])
    )
    has_data = F.col("gkg_files_received") > 0
    complete = F.col("gkg_files_received") == SLOTS_PER_DAY
    return (
        observed.withColumn("gkg_day_complete", complete)
        .withColumn(
            "observed_article_count",
            F.when(has_data, F.coalesce("observed_article_count", F.lit(0))),
        )
        .withColumn(
            "observed_source_count", F.when(has_data, F.coalesce("observed_source_count", F.lit(0)))
        )
        .withColumn("article_count", F.when(complete, F.col("observed_article_count")))
    )


def aggregate_noaa(events: DataFrame, *, county: bool = False) -> DataFrame:
    keys = [*HAZARD_KEYS, "county_fips"] if county else HAZARD_KEYS
    if "cz_type" in events.columns:
        events = events.filter(F.col("cz_type").isNull() | (F.col("cz_type") != "M"))
    if county:
        events = events.filter((F.col("cz_type") == "C") & F.col("county_fips").isNotNull())
    mapping = F.create_map(*[F.lit(value) for pair in NOAA_HAZARDS.items() for value in pair])
    return (
        events.dropDuplicates(["event_id"])
        .withColumn("hazard", F.coalesce(mapping[F.lower("event_type")], F.lit("unmapped_noaa")))
        .groupBy(*keys)
        .agg(
            F.count("event_id").alias("noaa_event_count"),
            F.sort_array(F.collect_set("event_type")).alias("noaa_event_types"),
            F.sum("property_damage_usd").alias("property_damage_usd"),
            F.sum("crop_damage_usd").alias("crop_damage_usd"),
            F.sum("deaths").alias("deaths"),
            F.sum("injuries").alias("injuries"),
        )
    )


def aggregate_disaster_news(articles: DataFrame, *, county: bool = False) -> DataFrame:
    keys = [*HAZARD_KEYS, "county_fips"] if county else HAZARD_KEYS
    if county:
        articles = county_articles(articles)
    groups = F.udf(gkg_hazards, T.ArrayType(T.StringType(), False))
    confident = F.udf(high_confidence_hazards, T.ArrayType(T.StringType(), False))
    high_confidence = F.array_contains("confident_hazards", F.col("hazard"))
    return (
        articles.withColumn("confident_hazards", confident("disaster_themes"))
        .withColumn("hazard", F.explode(groups("disaster_themes")))
        .groupBy(*keys)
        .agg(
            F.count_distinct("article_url").alias("observed_article_count"),
            F.count_distinct("source_domain").alias("observed_source_count"),
            F.count_distinct(F.when(high_confidence, F.col("article_url"))).alias(
                "high_confidence_article_count"
            ),
        )
    )


def add_news_metrics(rows: DataFrame, baseline: DataFrame, archive_days: DataFrame) -> DataFrame:
    keys = [*KEYS, "county_fips"] if "county_fips" in rows.columns else KEYS
    counts = (
        "observed_article_count",
        "observed_source_count",
        "high_confidence_article_count",
        "observed_total_article_count",
    )
    result = (
        rows.join(baseline, keys, "left")
        .join(archive_days, "coverage_date", "left")
        .fillna(0, subset=["gkg_files_received"])
    )
    has_files = F.col("gkg_files_received") > 0
    complete = F.col("gkg_files_received") == SLOTS_PER_DAY
    for column in counts:
        result = result.withColumn(column, F.when(has_files, F.coalesce(column, F.lit(0))))
    return (
        result.withColumn("gkg_day_complete", complete)
        .withColumn("article_count", F.when(complete, F.col("observed_article_count")))
        .withColumn("total_article_count", F.when(complete, F.col("observed_total_article_count")))
        .withColumn(
            "coverage_share",
            F.when(
                F.col("total_article_count") > 0,
                F.col("article_count") / F.col("total_article_count"),
            ),
        )
    )


def expand_event_days(noaa: DataFrame) -> DataFrame:
    return (
        noaa.withColumnRenamed("coverage_date", "event_start_date")
        .withColumn("lag_days", F.explode(F.sequence(F.lit(0), F.lit(FOLLOWUP_DAYS))))
        .withColumn("coverage_date", F.date_add("event_start_date", F.col("lag_days")))
    )


def daily_coverage(
    noaa: DataFrame,
    news: DataFrame,
    baseline: DataFrame,
    archive_days: DataFrame,
    event_days: DataFrame,
) -> DataFrame:
    keys = [*HAZARD_KEYS, "county_fips"] if "county_fips" in noaa.columns else HAZARD_KEYS
    windows = event_days.select(*keys).distinct().withColumn("within_noaa_window", F.lit(True))
    daily = noaa.join(news, keys, "full").join(windows, keys, "left")
    return add_news_metrics(daily, baseline, archive_days).fillna(
        {"noaa_event_count": 0, "within_noaa_window": False}
    )


def followup_coverage(
    event_days: DataFrame, news: DataFrame, baseline: DataFrame, archive_days: DataFrame
) -> DataFrame:
    keys = [*HAZARD_KEYS, "county_fips"] if "county_fips" in event_days.columns else HAZARD_KEYS
    joined = event_days.join(news, keys, "left")
    return add_news_metrics(joined, baseline, archive_days)


def serving_columns(rows: DataFrame, county_names: DataFrame, *, followup: bool) -> DataFrame:
    """Project the explicit Bundle 1 contract; ratios can be computed from stored counts."""
    if "county_fips" in rows.columns:
        rows = rows.join(county_names, ["state", "county_fips"], "left")
    else:
        rows = rows.withColumn("county_fips", F.lit(None).cast("string")).withColumn(
            "county_name", F.lit(None).cast("string")
        )
    temporal = (
        [F.col("event_start_date"), F.col("lag_days").alias("coverage_lag_days")]
        if followup
        else [F.col("within_noaa_window")]
    )
    return rows.select(
        "state",
        "county_fips",
        "county_name",
        "coverage_date",
        F.col("hazard").alias("disaster_type"),
        *temporal,
        "noaa_event_count",
        F.coalesce("noaa_event_types", F.array().cast("array<string>")).alias("noaa_event_types"),
        "property_damage_usd",
        "crop_damage_usd",
        "deaths",
        "injuries",
        "observed_article_count",
        "article_count",
        "observed_source_count",
        F.col("total_article_count").alias("baseline_article_count"),
        F.col("observed_total_article_count").alias("observed_baseline_article_count"),
        "high_confidence_article_count",
        F.col("gkg_files_received").cast("int").alias("gkg_files_received"),
        "gkg_day_complete",
    )


def baseline_columns(baseline: DataFrame, archive_days: DataFrame) -> DataFrame:
    """Every state (or county) and day with news, so shares can divide by all of its articles."""
    if "county_fips" not in baseline.columns:
        baseline = baseline.withColumn("county_fips", F.lit(None).cast("string"))
    rows = baseline.join(archive_days, "coverage_date", "left").fillna(
        0, subset=["gkg_files_received"]
    )
    complete = F.col("gkg_files_received") == SLOTS_PER_DAY
    return rows.select(
        "state",
        "county_fips",
        "coverage_date",
        F.when(complete, F.col("observed_total_article_count")).alias("baseline_article_count"),
        F.col("observed_total_article_count").alias("observed_baseline_article_count"),
        F.col("gkg_files_received").cast("int").alias("gkg_files_received"),
        complete.alias("gkg_day_complete"),
    )


def write_coverage_outputs(
    daily: list[DataFrame],
    followup: list[DataFrame],
    output: str,
    baseline: list[DataFrame] | None = None,
) -> None:
    """Write each combined geography table once into a fresh run directory."""
    daily[0].unionByName(daily[1]).write.mode("errorifexists").parquet(f"{output}/daily")
    followup[0].unionByName(followup[1]).write.mode("errorifexists").parquet(f"{output}/followup")
    if baseline:
        baseline[0].unionByName(baseline[1]).write.mode("errorifexists").parquet(
            f"{output}/baseline"
        )


def run_id(value: str) -> str:
    """A run folder name that cannot escape the date-range directory."""
    if not re.fullmatch(r"[A-Za-z0-9_-]{1,64}", value):
        raise ArgumentTypeError("use 1-64 letters, digits, '-' or '_'")
    return value


def parse_args(argv: list[str] | None = None):
    parser = date_range_parser(__doc__)
    parser.add_argument(
        "--run-id",
        type=run_id,
        help="Write run-<id> instead of a random id, so a caller knows the exact output",
    )
    return parse_date_range(parser, argv)


def main() -> None:
    args = parse_args()
    start, end = args.start, args.end
    root = data_root()
    os.environ.setdefault("PYSPARK_PYTHON", sys.executable)
    spark = (
        SparkSession.builder.appName("Join NOAA disasters and GDELT coverage")
        .config("spark.sql.session.timeZone", "UTC")
        .getOrCreate()
    )
    try:
        day = F.col("coverage_date")
        selected = day.between(start, end)
        followup = day.between(start, end + timedelta(days=FOLLOWUP_DAYS))
        recent = day.between(start - timedelta(days=FOLLOWUP_DAYS), end)
        events = spark.read.parquet(f"{root}/clean/noaa_events")
        county_names = (
            events.filter(F.col("county_fips").isNotNull())
            .groupBy("state", "county_fips")
            .agg(F.min("cz_name").alias("county_name"))
        )
        articles = spark.read.parquet(f"{root}/clean/gdelt_disasters").where(followup)
        archive_days = spark.read.parquet(f"{root}/clean/gdelt_days").where(followup)
        output = f"{root}/curated/disaster_coverage/{start}_{end}/run-{args.run_id or uuid4().hex}"
        daily_outputs, followup_outputs, baseline_outputs, cached = [], [], [], []
        for county in (False, True):
            noaa = aggregate_noaa(events.where(recent), county=county).cache()
            news = aggregate_disaster_news(articles, county=county).cache()
            cached.extend([noaa, news])
            baseline_name = "gdelt_county_baseline" if county else "gdelt_baseline"
            baseline = spark.read.parquet(f"{root}/clean/{baseline_name}").where(followup)
            event_days = expand_event_days(noaa)
            daily = daily_coverage(
                noaa.where(selected), news.where(selected), baseline, archive_days, event_days
            )
            timeline = followup_coverage(
                event_days.where(F.col("event_start_date").between(start, end)),
                news,
                baseline,
                archive_days,
            )
            daily_outputs.append(serving_columns(daily, county_names, followup=False))
            followup_outputs.append(serving_columns(timeline, county_names, followup=True))
            baseline_outputs.append(baseline_columns(baseline.where(selected), archive_days))
        write_coverage_outputs(daily_outputs, followup_outputs, output, baseline_outputs)
        for frame in cached:
            frame.unpersist()
        print(f"Daily coverage and event follow-up written to {output}")
    finally:
        spark.stop()


if __name__ == "__main__":
    main()

"""Build clean disaster records, all-news denominators and archive counts in Parquet."""

import os
import re
import sys

from pyspark import StorageLevel
from pyspark.sql import DataFrame, SparkSession
from pyspark.sql import functions as F

from news_and_bias.config import data_root
from news_and_bias.parsing import parse_noaa_event, read_gkg_articles
from news_and_bias.schemas import GKG_ARTICLE_SCHEMA, NOAA_EVENT_COLUMNS, NOAA_EVENT_SCHEMA

GKG_ARCHIVE_SLOT = r"/(\d{8}(?:[01]\d|2[0-3])(?:00|15|30|45)00)\.gkg\.csv\.zip$"
NOAA_VERSION = re.compile(r"StormEvents_details-ftp_v1\.0_d(\d{4})_c\d{8}\.csv\.gz$")


def clean_gkg(spark: SparkSession, archives: DataFrame) -> DataFrame:
    rows = archives.select("content").rdd.flatMap(lambda row: read_gkg_articles(row.content))
    return spark.createDataFrame(rows, GKG_ARTICLE_SCHEMA).withColumn(
        "coverage_date", F.to_date("seen_at_utc")
    )


def archive_counts(archives: DataFrame) -> DataFrame:
    return (
        archives.select(F.regexp_extract("path", GKG_ARCHIVE_SLOT, 1).alias("slot"))
        .filter(F.col("slot") != "")
        .withColumn("coverage_date", F.to_date(F.substring("slot", 1, 8), "yyyyMMdd"))
        .groupBy("coverage_date")
        .agg(F.count_distinct("slot").alias("gkg_files_received"))
    )


def county_articles(articles: DataFrame) -> DataFrame:
    return articles.withColumn("county_fips", F.explode("county_fips_codes"))


def daily_news_baseline(articles: DataFrame, *, county: bool = False) -> DataFrame:
    keys = ["state", "coverage_date"]
    if county:
        articles = county_articles(articles)
        keys.append("county_fips")
    return articles.groupBy(*keys).agg(
        F.count_distinct("article_url").alias("observed_total_article_count")
    )


def newest_noaa_files(spark: SparkSession, root: str) -> list[str]:
    paths = (
        spark.read.format("binaryFile")
        .option("pathGlobFilter", "StormEvents_details-*.csv.gz")
        .load(f"{root}/raw/noaa")
        .select("path")
    )
    newest = {}
    for row in paths.toLocalIterator():
        name = row.path.rsplit("/", 1)[-1]
        match = NOAA_VERSION.fullmatch(name)
        if match and (match[1] not in newest or name > newest[match[1]].rsplit("/", 1)[-1]):
            newest[match[1]] = row.path
    if not newest:
        raise ValueError("No NOAA Storm Events Details archives found under raw/noaa")
    return sorted(newest.values())


def clean_noaa(spark: SparkSession, paths: list[str]) -> DataFrame:
    def parse_row(row):
        try:
            event = parse_noaa_event(row.asDict())
            if event is None:
                raise ValueError(f"Unsupported or missing STATE: {row.STATE!r}")
            return (*event, row.EVENT_ID)
        except ValueError as error:
            return (*([None] * (len(NOAA_EVENT_SCHEMA) - 2)), [str(error)], row.EVENT_ID)

    raw = spark.read.options(header=True, multiLine=True, escape='"').csv(paths)
    rows = raw.select(*NOAA_EVENT_COLUMNS).rdd.map(parse_row)
    return spark.createDataFrame(rows, NOAA_EVENT_SCHEMA).withColumn(
        "coverage_date", F.to_date("began_at_utc")
    )


def main() -> None:
    root = data_root()
    os.environ.setdefault("PYSPARK_PYTHON", sys.executable)
    spark = (
        SparkSession.builder.appName("Clean disaster coverage data")
        .config("spark.sql.session.timeZone", "UTC")
        .getOrCreate()
    )
    try:
        archives = (
            spark.read.format("binaryFile")
            .option("pathGlobFilter", "*.gkg.csv.zip")
            .load(f"{root}/raw/gdelt_history")
        )
        articles = clean_gkg(spark, archives).persist(StorageLevel.DISK_ONLY)
        articles.filter(F.size("disaster_themes") > 0).write.mode("overwrite").partitionBy(
            "coverage_date"
        ).parquet(f"{root}/clean/gdelt_disasters")
        (
            daily_news_baseline(articles)
            .write.mode("overwrite")
            .partitionBy("coverage_date")
            .parquet(f"{root}/clean/gdelt_baseline")
        )
        (
            daily_news_baseline(articles, county=True)
            .write.mode("overwrite")
            .partitionBy("coverage_date")
            .parquet(f"{root}/clean/gdelt_county_baseline")
        )
        articles.unpersist()
        archive_counts(archives).write.mode("overwrite").parquet(f"{root}/clean/gdelt_days")
        events = clean_noaa(spark, newest_noaa_files(spark, root)).persist()
        valid_events = events.filter(F.col("event_id").isNotNull())
        valid_events.drop("input_event_id").write.mode("overwrite").partitionBy(
            "coverage_date"
        ).parquet(f"{root}/clean/noaa_events")
        issues = events.filter(F.size("quality_issues") > 0).select(
            "input_event_id", F.col("event_id").isNull().alias("rejected"), "quality_issues"
        )
        issues.write.mode("overwrite").parquet(f"{root}/clean/noaa_quality")
        issues.groupBy("rejected").count().show()
        events.unpersist()
    finally:
        spark.stop()


if __name__ == "__main__":
    main()

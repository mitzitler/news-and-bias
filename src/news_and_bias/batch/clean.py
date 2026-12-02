"""Build clean flood Parquet tables and a GDELT archive count per UTC date."""

import os
import re
import sys

from pyspark.sql import DataFrame, SparkSession
from pyspark.sql import functions as F

from news_and_bias.config import data_root
from news_and_bias.parsing import NOAA_FLOOD_TYPES, parse_noaa_flood, read_gkg_archive
from news_and_bias.schemas import GKG_FLOOD_SCHEMA, NOAA_FLOOD_COLUMNS, NOAA_FLOOD_SCHEMA

GKG_ARCHIVE_SLOT = r"/(\d{8}(?:[01]\d|2[0-3])(?:00|15|30|45)00)\.gkg\.csv\.zip$"
NOAA_VERSION = re.compile(r"StormEvents_details-ftp_v1\.0_d(\d{4})_c\d{8}\.csv\.gz$")


def clean_gkg(spark: SparkSession, archives: DataFrame) -> DataFrame:
    rows = archives.select("content").rdd.flatMap(lambda row: read_gkg_archive(row.content))
    return spark.createDataFrame(rows, GKG_FLOOD_SCHEMA).withColumn(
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
    raw = spark.read.options(header=True, multiLine=True, escape='"').csv(paths)
    rows = raw.select(*NOAA_FLOOD_COLUMNS).filter(F.col("EVENT_TYPE").isin(*NOAA_FLOOD_TYPES))
    floods = rows.rdd.map(lambda row: parse_noaa_flood(row.asDict())).filter(
        lambda row: row is not None
    )
    return spark.createDataFrame(floods, NOAA_FLOOD_SCHEMA).withColumn(
        "coverage_date", F.to_date("began_at_utc")
    )


def main() -> None:
    root = data_root()
    os.environ.setdefault("PYSPARK_PYTHON", sys.executable)
    spark = (
        SparkSession.builder.appName("Clean flood coverage data")
        .config("spark.sql.session.timeZone", "UTC")
        .getOrCreate()
    )
    try:
        archives = (
            spark.read.format("binaryFile")
            .option("pathGlobFilter", "*.gkg.csv.zip")
            .load(f"{root}/raw/gdelt_history")
        )
        clean_gkg(spark, archives).write.mode("overwrite").partitionBy("coverage_date").parquet(
            f"{root}/clean/gdelt"
        )
        archive_counts(archives).write.mode("overwrite").parquet(f"{root}/clean/gdelt_days")
        clean_noaa(spark, newest_noaa_files(spark, root)).write.mode("overwrite").partitionBy(
            "coverage_date"
        ).parquet(f"{root}/clean/noaa")
    finally:
        spark.stop()


if __name__ == "__main__":
    main()

"""Compare documented floods and flood-related news mentions by state and UTC day."""

from pyspark.sql import DataFrame, SparkSession
from pyspark.sql import functions as F

from news_and_bias.config import data_root, date_range_arguments

KEYS = ["state", "coverage_date"]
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


def main() -> None:
    start, end = date_range_arguments(__doc__)
    root = data_root()
    spark = (
        SparkSession.builder.appName("Join NOAA flood records and GDELT coverage")
        .config("spark.sql.session.timeZone", "UTC")
        .getOrCreate()
    )
    try:
        date_filter = F.col("coverage_date").between(start, end)
        noaa = spark.read.parquet(f"{root}/clean/noaa").where(date_filter)
        gdelt = spark.read.parquet(f"{root}/clean/gdelt").where(date_filter)
        archive_days = spark.read.parquet(f"{root}/clean/gdelt_days").where(date_filter)
        results = summarize_coverage(noaa, gdelt, archive_days)
        output = f"{root}/curated/flood_coverage/{start}_{end}"
        results.write.mode("overwrite").parquet(output)
        print(f"Historical flood coverage written to {output}")
        spark.read.parquet(output).orderBy("coverage_date", "state").show(30, truncate=False)
    finally:
        spark.stop()


if __name__ == "__main__":
    main()

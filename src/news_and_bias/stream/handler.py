"""Spark Structured Streaming job reading GKG messages from Kafka into Postgres."""

import os
import sys
from argparse import ArgumentParser
from datetime import UTC, datetime, timedelta
from itertools import islice
from pathlib import Path
from urllib.parse import urldefrag, urlsplit

import pyspark
from psycopg import sql
from pyspark.sql import DataFrame, SparkSession
from pyspark.sql import functions as F
from pyspark.sql import types as T

from news_and_bias.config import data_root, kafka_bootstrap, kafka_topic_gkg
from news_and_bias.hazards import gkg_hazards
from news_and_bias.parsing import disaster_themes, us_states
from news_and_bias.schemas import GKG_MESSAGE_SCHEMA
from news_and_bias.serving.postgres import (
    connect_postgres,
    upsert_live_baseline,
    upsert_live_coverage,
)

BASELINE_METRIC = "__BASELINE__"
DEFAULT_SHUFFLE_PARTITIONS = 8


def extract_disaster_types(themes: str | None) -> list[str]:
    """Map GKG NATURAL_DISASTER_* tags into canonical lowercase disaster types."""
    if not themes:
        return []
    return gkg_hazards(sorted(disaster_themes(themes)))


def extract_us_states(locations: str | None) -> list[str]:
    """Extract sorted unique US state postal codes from V2Locations."""
    if not locations:
        return []
    return sorted(us_states(locations))


def normalize_article_url(url: str | None) -> str | None:
    """Article identity used for deduplication, matching the batch parser.

    ``parse_gkg_article`` strips whitespace and drops the ``#fragment``, so
    ``.../flood#one`` and ``.../flood#two`` are one article in both layers.
    """
    if not url:
        return None
    try:
        return urldefrag(url.strip()).url or None
    except ValueError:
        return None


def extract_source_host(source_name: str | None, url: str | None) -> str | None:
    """Validate article URL and normalize the source hostname."""
    if not url:
        return None
    try:
        parsed_url = urlsplit(url.strip())
    except ValueError:
        return None
    hostname = parsed_url.hostname
    if parsed_url.scheme not in {"http", "https"} or not hostname:
        return None
    cleaned_source = (source_name or "").strip().lower().removeprefix("www.")
    normalized_host = hostname.lower().removeprefix("www.")
    return cleaned_source or normalized_host


def default_checkpoint_location() -> str:
    """Default checkpoint path under DATA_ROOT, keeping URI schemes such as hdfs:// intact."""
    explicit = os.getenv("SPARK_CHECKPOINT_DIR")
    if explicit:
        return explicit
    root = data_root()
    if "://" in root:
        # pathlib collapses "//" and would turn hdfs://host/... into hdfs:/host/...
        return f"{root.rstrip('/')}/checkpoints/gdelt_stream"
    return str(Path(root) / "checkpoints" / "gdelt_stream")


def default_kafka_package() -> str:
    return os.getenv(
        "SPARK_KAFKA_PACKAGE",
        f"org.apache.spark:spark-sql-kafka-0-10_2.13:{pyspark.__version__}",
    )


def build_spark_session(
    app_name: str = "GDELT disaster live streaming",
    *,
    master: str | None = None,
    include_kafka: bool = True,
    shuffle_partitions: int | None = None,
) -> SparkSession:
    partitions = (
        shuffle_partitions
        if shuffle_partitions is not None
        else int(os.getenv("SPARK_SHUFFLE_PARTITIONS", str(DEFAULT_SHUFFLE_PARTITIONS)))
    )
    if partitions < 1:
        raise ValueError("shuffle_partitions must be positive")

    resolved_master = master or os.getenv("SPARK_MASTER")
    is_local = bool(resolved_master and resolved_master.startswith("local"))

    builder = (
        SparkSession.builder.appName(app_name)
        .config("spark.sql.session.timeZone", "UTC")
        .config("spark.sql.shuffle.partitions", str(partitions))
    )
    if resolved_master:
        builder = builder.master(resolved_master)
    driver_host = os.getenv("SPARK_DRIVER_HOST")
    driver_bind = os.getenv("SPARK_DRIVER_BIND_ADDRESS")
    if is_local:
        os.environ.setdefault("PYSPARK_PYTHON", sys.executable)
        os.environ.setdefault("PYSPARK_DRIVER_PYTHON", sys.executable)
        os.environ.setdefault("SPARK_LOCAL_IP", "127.0.0.1")
        driver_host = driver_host or "127.0.0.1"
        driver_bind = driver_bind or "127.0.0.1"
    if driver_host:
        builder = builder.config("spark.driver.host", driver_host)
    if driver_bind:
        builder = builder.config("spark.driver.bindAddress", driver_bind)
    if include_kafka:
        builder = builder.config("spark.jars.packages", default_kafka_package())
    return builder.getOrCreate()


def parse_kafka_messages(kafka_df: DataFrame) -> DataFrame:
    """Decode Kafka JSON payloads using GKG_MESSAGE_SCHEMA and drop malformed rows."""
    return (
        kafka_df.select(
            F.from_json(F.col("value").cast("string"), GKG_MESSAGE_SCHEMA).alias("message")
        )
        .select("message.*")
        .withColumn("gkg_record_id", F.trim(F.col("gkg_record_id")))
        .filter(
            (F.length(F.col("gkg_record_id")) > 0)
            & F.col("seen_at_utc").isNotNull()
            & (F.length(F.trim(F.col("url"))) > 0)
        )
    )


def aggregate_live_windows(
    messages_df: DataFrame,
    *,
    window_duration: str = "15 minutes",
    slide_duration: str | None = None,
    watermark_delay: str = "1 hour",
) -> DataFrame:
    """Compute per-state disaster and baseline window aggregates for live_coverage."""
    if not window_duration.strip():
        raise ValueError("window_duration must be non-empty")
    if not watermark_delay.strip():
        raise ValueError("watermark_delay must be non-empty")
    if slide_duration is not None and not slide_duration.strip():
        raise ValueError("slide_duration must be non-empty when provided")

    states_udf = F.udf(extract_us_states, T.ArrayType(T.StringType(), False))
    disasters_udf = F.udf(extract_disaster_types, T.ArrayType(T.StringType(), False))
    source_host_udf = F.udf(extract_source_host, T.StringType())
    article_url_udf = F.udf(normalize_article_url, T.StringType())

    window_spec = (
        F.window("seen_at_utc", window_duration, slide_duration)
        if slide_duration
        else F.window("seen_at_utc", window_duration)
    )
    exploded = (
        messages_df.withWatermark("seen_at_utc", watermark_delay)
        .withColumn("article_url", article_url_udf("url"))
        .withColumn("source_host", source_host_udf("source_name", "article_url"))
        .filter(F.col("source_host").isNotNull())
        .withColumn("states", states_udf("locations"))
        .filter(F.size("states") > 0)
        .withColumn("disaster_types", disasters_udf("themes"))
        .withColumn(
            "metric_types",
            F.array_union(F.array(F.lit(BASELINE_METRIC)), F.col("disaster_types")),
        )
        .withColumn("window", window_spec)
        # The window column inherits the event-time watermark; keep only one event-time column.
        .drop("seen_at_utc")
        .withColumn("state", F.explode("states"))
        .withColumn("disaster_type", F.explode("metric_types"))
    )

    # Count each article URL once per (window, state, hazard), matching the batch layer's
    # count_distinct(article_url). Deduplicating after the explode keeps the union of
    # hazards/states when GDELT emits several records (different IDs) for one URL.
    # "window" is the watermarked event-time column, so in streaming the dedup state for a
    # window is evicted together with that window's aggregation state.
    deduped = exploded.dropDuplicates(["window", "state", "disaster_type", "article_url"])

    return (
        deduped.groupBy(F.col("window"), F.col("state"), F.col("disaster_type"))
        .agg(
            F.count(F.lit(1)).alias("observed_article_count"),
            F.approx_count_distinct("source_host").alias("observed_source_count"),
        )
        .select(
            F.col("state"),
            F.col("disaster_type"),
            F.unix_timestamp(F.col("window.start")).alias("window_start_epoch"),
            F.unix_timestamp(F.col("window.end")).alias("window_end_epoch"),
            F.col("observed_article_count"),
            F.col("observed_source_count"),
        )
    )


def _window_key(row) -> tuple[str, datetime, datetime]:
    window_start = datetime.fromtimestamp(int(row.window_start_epoch), tz=UTC)
    window_end = datetime.fromtimestamp(int(row.window_end_epoch), tz=UTC)
    return row.state, window_start, window_end


def _build_live_row(row, baseline_by_key: dict[tuple[str, datetime, datetime], int]) -> dict:
    state, window_start, window_end = _window_key(row)
    return {
        "state": state,
        "coverage_date": window_start.date(),
        "disaster_type": row.disaster_type,
        "window_start": window_start,
        "window_end": window_end,
        "observed_article_count": int(row.observed_article_count),
        "baseline_article_count": baseline_by_key.get((state, window_start, window_end)),
        "observed_source_count": int(row.observed_source_count),
    }


WindowKey = tuple[str, datetime, datetime]
# Cached baselines are kept this long past the newest window seen, well past the watermark.
BASELINE_CACHE_RETENTION = timedelta(days=2)


def _stored_baselines(connection, keys: set[WindowKey]) -> dict[WindowKey, int]:
    """Recover state-window baselines in bounded batches, including after a restart."""
    found: dict[WindowKey, int] = {}
    pending = iter(keys)
    with connection.cursor() as cursor:
        while batch := list(islice(pending, 1000)):
            cursor.execute(
                "WITH requested AS (SELECT * FROM unnest(%s::text[], %s::date[], "
                "%s::timestamptz[], %s::timestamptz[]) "
                "AS k(state, coverage_date, window_start, window_end)) "
                "SELECT k.state, k.window_start, k.window_end, "
                "max(l.baseline_article_count) AS baseline "
                "FROM requested k JOIN live_coverage l ON l.state = k.state "
                "AND l.coverage_date = k.coverage_date AND l.window_start = k.window_start "
                "AND l.window_end = k.window_end AND l.county_fips IS NULL "
                "GROUP BY k.state, k.window_start, k.window_end",
                (
                    [key[0] for key in batch],
                    [key[1].date() for key in batch],
                    [key[1] for key in batch],
                    [key[2] for key in batch],
                ),
            )
            for row in cursor.fetchall():
                state, start, end, value = (
                    (row["state"], row["window_start"], row["window_end"], row["baseline"])
                    if isinstance(row, dict)
                    else row
                )
                if value is not None:
                    found[(state, start, end)] = int(value)
    return found


def write_live_batch(
    batch_df: DataFrame,
    _batch_id: int,
    *,
    postgres_dsn: str | None = None,
    batch_size: int = 1000,
    schema_name: str | None = None,
    baseline_cache: dict[WindowKey, int] | None = None,
) -> int:
    """Persist one micro-batch of window counts to live_coverage via upsert_live_coverage.

    Every window baseline in the batch also goes to live_baseline, including windows with no
    disaster article, which have no live_coverage row to carry it.

    In update mode a micro-batch carries only the aggregates that changed. When a known URL
    gains a hazard tag, the hazard row changes but the window's baseline does not, so the batch
    has no baseline row. The baseline then comes from ``baseline_cache`` (baselines this stream
    already saw) or from rows already stored for that window, instead of overwriting it with NULL.
    """
    if batch_size < 1:
        raise ValueError("batch_size must be positive")
    rows = batch_df.collect()
    if not rows:
        return 0

    baseline_by_key = {
        _window_key(row): int(row.observed_article_count)
        for row in rows
        if row.disaster_type == BASELINE_METRIC
    }
    if baseline_cache is not None:
        baseline_cache.update(baseline_by_key)
        if baseline_cache:
            cutoff = max(end for _, _, end in baseline_cache) - BASELINE_CACHE_RETENTION
            for key in [key for key in baseline_cache if key[2] < cutoff]:
                del baseline_cache[key]
    known = {**(baseline_cache or {}), **baseline_by_key}
    hazard_rows = [row for row in rows if row.disaster_type != BASELINE_METRIC]

    with connect_postgres(postgres_dsn) as connection:
        if schema_name:
            with connection.cursor() as cursor:
                cursor.execute(
                    sql.SQL("SET LOCAL search_path TO {}").format(sql.Identifier(schema_name))
                )
        missing = {_window_key(row) for row in hazard_rows} - known.keys()
        if missing:
            recovered = _stored_baselines(connection, missing)
            known.update(recovered)
            if baseline_cache is not None:
                baseline_cache.update(recovered)
        disaster_rows = [_build_live_row(row, known) for row in hazard_rows]
        written = upsert_live_coverage(connection, disaster_rows, batch_size=batch_size)
        if baseline_by_key:
            upsert_live_baseline(
                connection,
                [
                    {
                        "state": state,
                        "coverage_date": window_start.date(),
                        "window_start": window_start,
                        "window_end": window_end,
                        "baseline_article_count": count,
                    }
                    for (state, window_start, window_end), count in baseline_by_key.items()
                ],
                batch_size=batch_size,
            )
            # Refresh existing disaster rows if non-disaster baseline articles updated later.
            with connection.cursor() as cursor:
                cursor.executemany(
                    "UPDATE live_coverage "
                    "SET baseline_article_count = %s, updated_at = now() "
                    "WHERE state = %s AND county_fips IS NULL "
                    "AND coverage_date = %s "
                    "AND window_start = %s AND window_end = %s "
                    "AND baseline_article_count IS DISTINCT FROM %s",
                    [
                        (count, state, window_start.date(), window_start, window_end, count)
                        for (state, window_start, window_end), count in baseline_by_key.items()
                    ],
                )
    return written


def read_kafka_gkg_stream(
    spark: SparkSession,
    *,
    bootstrap_servers: str | None = None,
    topic: str | None = None,
    starting_offsets: str = "latest",
    fail_on_data_loss: bool = False,
) -> DataFrame:
    return (
        spark.readStream.format("kafka")
        .option("kafka.bootstrap.servers", bootstrap_servers or kafka_bootstrap())
        .option("subscribe", topic or kafka_topic_gkg())
        .option("startingOffsets", starting_offsets)
        .option("failOnDataLoss", str(fail_on_data_loss).lower())
        .load()
    )


def start_live_stream(
    spark: SparkSession,
    *,
    bootstrap_servers: str | None = None,
    topic: str | None = None,
    checkpoint_location: str | None = None,
    postgres_dsn: str | None = None,
    starting_offsets: str = "latest",
    window_duration: str = "15 minutes",
    slide_duration: str | None = None,
    watermark_delay: str = "1 hour",
    processing_time: str | None = None,
    available_now: bool = False,
    batch_size: int = 1000,
    schema_name: str | None = None,
):
    if batch_size < 1:
        raise ValueError("batch_size must be positive")
    if available_now and processing_time:
        raise ValueError("available_now cannot be combined with processing_time")
    if not starting_offsets.strip():
        raise ValueError("starting_offsets must be non-empty")
    checkpoint = (checkpoint_location or "").strip() or default_checkpoint_location()
    if "://" not in checkpoint:
        Path(checkpoint).mkdir(parents=True, exist_ok=True)
    raw_stream = read_kafka_gkg_stream(
        spark,
        bootstrap_servers=bootstrap_servers,
        topic=topic,
        starting_offsets=starting_offsets,
    )
    aggregated = aggregate_live_windows(
        parse_kafka_messages(raw_stream),
        window_duration=window_duration,
        slide_duration=slide_duration,
        watermark_delay=watermark_delay,
    )
    # Baselines seen by this stream, for micro-batches that only update a hazard aggregate.
    baseline_cache: dict[WindowKey, int] = {}
    writer = (
        aggregated.writeStream.outputMode("update")
        .option("checkpointLocation", checkpoint)
        .foreachBatch(
            lambda batch_df, batch_id: write_live_batch(
                batch_df,
                batch_id,
                postgres_dsn=postgres_dsn,
                batch_size=batch_size,
                schema_name=schema_name,
                baseline_cache=baseline_cache,
            )
        )
    )
    if available_now:
        writer = writer.trigger(availableNow=True)
    elif processing_time:
        writer = writer.trigger(processingTime=processing_time)
    return writer.start()


def main(argv: list[str] | None = None) -> None:
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--master", default=None)
    parser.add_argument("--bootstrap-servers", default=None)
    parser.add_argument("--topic", default=None)
    parser.add_argument("--checkpoint-location", default=None)
    parser.add_argument("--postgres-url", default=None)
    parser.add_argument("--starting-offsets", default="latest")
    parser.add_argument("--window-duration", default="15 minutes")
    parser.add_argument("--slide-duration", default=None)
    parser.add_argument("--watermark-delay", default="1 hour")
    parser.add_argument("--processing-time", default=None)
    parser.add_argument("--available-now", action="store_true")
    parser.add_argument("--batch-size", type=int, default=1000)
    parser.add_argument("--shuffle-partitions", type=int, default=None)
    args = parser.parse_args(argv)
    if args.batch_size < 1:
        parser.error("--batch-size must be positive")
    if args.shuffle_partitions is not None and args.shuffle_partitions < 1:
        parser.error("--shuffle-partitions must be positive")
    if args.available_now and args.processing_time:
        parser.error("--available-now cannot be combined with --processing-time")
    if not args.window_duration.strip():
        parser.error("--window-duration must be non-empty")
    if args.slide_duration is not None and not args.slide_duration.strip():
        parser.error("--slide-duration must be non-empty when provided")
    if not args.watermark_delay.strip():
        parser.error("--watermark-delay must be non-empty")
    if not args.starting_offsets.strip():
        parser.error("--starting-offsets must be non-empty")

    spark = build_spark_session(master=args.master, shuffle_partitions=args.shuffle_partitions)
    try:
        query = start_live_stream(
            spark,
            bootstrap_servers=args.bootstrap_servers,
            topic=args.topic,
            checkpoint_location=args.checkpoint_location,
            postgres_dsn=args.postgres_url,
            starting_offsets=args.starting_offsets,
            window_duration=args.window_duration,
            slide_duration=args.slide_duration,
            watermark_delay=args.watermark_delay,
            processing_time=args.processing_time,
            available_now=args.available_now,
            batch_size=args.batch_size,
        )
        query.awaitTermination()
    finally:
        spark.stop()


if __name__ == "__main__":
    main()

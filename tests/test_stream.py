"""Unit, Spark Structured Streaming, and Postgres integration tests for stream.handler."""

import json
import os
import sys
from datetime import UTC, date, datetime, timedelta
from uuid import uuid4

import pytest
from psycopg import sql
from pyspark.sql import SparkSession

from news_and_bias.serving.postgres import connect_postgres, initialize_postgres, read_live_coverage
from news_and_bias.stream.handler import (
    _stored_baselines,
    aggregate_live_windows,
    build_spark_session,
    extract_disaster_types,
    extract_source_host,
    extract_us_states,
    main,
    parse_kafka_messages,
    start_live_stream,
    write_live_batch,
)


def _gkg_payload(
    record_id: str,
    seen_at_iso: str,
    themes: str,
    locations: str,
    *,
    source_name: str = "example.com",
    url: str | None = None,
) -> str:
    # Distinct records default to distinct article URLs; pass url= to share one.
    if url is None:
        url = f"https://www.example.com/story/{record_id.strip()}"
    return json.dumps(
        {
            "gkg_record_id": record_id,
            "seen_at_utc": seen_at_iso,
            "source_name": source_name,
            "url": url,
            "themes": themes,
            "locations": locations,
            "tone": "-2.5,1.0,3.5,4.5,12.0,0,300",
        }
    )


@pytest.fixture(scope="module")
def local_spark() -> SparkSession:
    spark = build_spark_session(
        app_name="test-stream-handler",
        master="local[2]",
        include_kafka=False,
        shuffle_partitions=2,
    )
    try:
        yield spark
    finally:
        spark.stop()


@pytest.fixture
def isolated_pg_schema():
    dsn = os.getenv("POSTGRES_TEST_DSN")
    if not dsn:
        pytest.skip("Set POSTGRES_TEST_DSN")
    schema_name = f"test_{uuid4().hex}"
    with connect_postgres(dsn) as connection:
        with connection.cursor() as cursor:
            cursor.execute(sql.SQL("CREATE SCHEMA {}").format(sql.Identifier(schema_name)))
            cursor.execute(
                sql.SQL("SET LOCAL search_path TO {}").format(sql.Identifier(schema_name))
            )
        initialize_postgres(connection)
    try:
        yield dsn, schema_name
    finally:
        with connect_postgres(dsn) as connection:
            with connection.cursor() as cursor:
                cursor.execute(
                    sql.SQL("DROP SCHEMA IF EXISTS {} CASCADE").format(sql.Identifier(schema_name))
                )


def test_helpers_extract_disasters_states_and_hosts() -> None:
    assert extract_disaster_types("NATURAL_DISASTER_FLOODS,10;NATURAL_DISASTER_FLASH_FLOOD") == [
        "flood"
    ]
    assert extract_disaster_types("NATURAL_DISASTER_WILDFIRE;NATURAL_DISASTER_HURRICANE,42") == [
        "tropical_storm",
        "wildfire",
    ]
    assert extract_disaster_types("NATURAL_DISASTER_METEORITE") == ["unmapped_gdelt"]
    assert extract_disaster_types("TAX_FNCACT;ECON_TAXATION") == []
    assert extract_disaster_types(None) == []

    assert extract_us_states(
        "2#Texas, United States#US#USTX##31.1#-97.6#TX#33;"
        "3#Los Angeles#US#USCA##34.0#-118.2#CA#10;"
        "1#France#FR#FR##46#2#FR#1"
    ) == ["CA", "TX"]
    assert extract_us_states("") == []

    assert extract_source_host("", "https://www.reuters.com/world/storm") == "reuters.com"
    assert extract_source_host("www.NYTimes.com", "https://www.nytimes.com/2025/storm") == (
        "nytimes.com"
    )
    assert extract_source_host("nytimes.com", "https://www.nytimes.com/2025/storm") == "nytimes.com"
    assert extract_source_host("bad", "ftp://example.com/file") is None
    assert extract_source_host("example.com", "   ") is None


def test_parse_and_aggregate_without_postgres(local_spark) -> None:
    tx_loc = "2#Texas, United States#US#USTX##31.1#-97.6#TX#33"
    ca_loc = "3#California, United States#US#USCA##36.7#-119.4#CA#10"
    rows = [
        (
            _gkg_payload(
                "p1",
                "2025-12-02T01:02:00+00:00",
                "NATURAL_DISASTER_FLOOD",
                tx_loc,
                source_name="www.Reuters.com",
            ),
        ),
        (
            _gkg_payload(
                "p2",
                "2025-12-02T01:04:00+00:00",
                "TAX_FNCACT",
                tx_loc,
                source_name="",
                url="https://www.reuters.com/news",
            ),
        ),
        # Blank record IDs and blank URLs must be dropped rather than collapsed on empty keys.
        (_gkg_payload("   ", "2025-12-02T01:05:00+00:00", "NATURAL_DISASTER_FLOOD", tx_loc),),
        (
            _gkg_payload(
                "p3",
                "2025-12-02T01:06:00+00:00",
                "NATURAL_DISASTER_FLOOD",
                tx_loc,
                url="   ",
            ),
        ),
        # Multi-disaster, multi-state article sent twice with leading/trailing whitespace.
        (
            _gkg_payload(
                " p4 ",
                "2025-12-02T01:07:00+00:00",
                "NATURAL_DISASTER_FLOOD;NATURAL_DISASTER_HURRICANE",
                f"{tx_loc};{ca_loc}",
                source_name="apnews.com",
            ),
        ),
        (
            _gkg_payload(
                "p4",
                "2025-12-02T01:07:00+00:00",
                "NATURAL_DISASTER_FLOOD;NATURAL_DISASTER_HURRICANE",
                f"{tx_loc};{ca_loc}",
                source_name="apnews.com",
            ),
        ),
        ("not-json",),
    ]
    raw_df = local_spark.createDataFrame(rows, ["value"])
    agg = aggregate_live_windows(parse_kafka_messages(raw_df)).collect()
    counts = {(row.state, row.disaster_type): row.observed_article_count for row in agg}
    sources = {(row.state, row.disaster_type): row.observed_source_count for row in agg}
    assert counts == {
        ("TX", "__BASELINE__"): 3,
        ("TX", "flood"): 2,
        ("TX", "tropical_storm"): 1,
        ("CA", "__BASELINE__"): 1,
        ("CA", "flood"): 1,
        ("CA", "tropical_storm"): 1,
    }
    # www.Reuters.com + "" (reuters.com) collapse to 1 source; + apnews.com = 2 sources.
    assert sources[("TX", "__BASELINE__")] == 2
    assert sources[("TX", "flood")] == 2


def test_build_spark_session_cluster_vs_local(monkeypatch) -> None:
    from types import SimpleNamespace

    from news_and_bias.stream import handler

    def make_dummy_builder():
        state = {"master": None, "configs": {}}
        builder = SimpleNamespace(state=state)
        builder.appName = lambda _name: builder
        builder.master = lambda url: state.__setitem__("master", url) or builder
        builder.config = lambda key, val: state["configs"].__setitem__(key, val) or builder
        builder.getOrCreate = lambda: state
        return builder

    for var in (
        "SPARK_MASTER",
        "PYSPARK_PYTHON",
        "PYSPARK_DRIVER_PYTHON",
        "SPARK_LOCAL_IP",
        "SPARK_DRIVER_HOST",
        "SPARK_DRIVER_BIND_ADDRESS",
        "SPARK_SHUFFLE_PARTITIONS",
    ):
        monkeypatch.delenv(var, raising=False)

    monkeypatch.setattr(handler.SparkSession, "builder", make_dummy_builder())
    cluster_session = build_spark_session(master=None, include_kafka=False)
    assert cluster_session["master"] is None
    assert cluster_session["configs"]["spark.sql.shuffle.partitions"] == "8"
    assert cluster_session["configs"]["spark.sql.session.timeZone"] == "UTC"
    assert "spark.driver.host" not in cluster_session["configs"]
    assert "spark.driver.bindAddress" not in cluster_session["configs"]
    assert "PYSPARK_PYTHON" not in os.environ
    assert "SPARK_LOCAL_IP" not in os.environ

    monkeypatch.setattr(handler.SparkSession, "builder", make_dummy_builder())
    yarn_session = build_spark_session(master="yarn", include_kafka=False)
    assert yarn_session["master"] == "yarn"
    assert "spark.driver.host" not in yarn_session["configs"]
    assert "PYSPARK_PYTHON" not in os.environ

    monkeypatch.setattr(handler.SparkSession, "builder", make_dummy_builder())
    local_session = build_spark_session(
        master="local[2]", include_kafka=False, shuffle_partitions=4
    )
    assert local_session["master"] == "local[2]"
    assert local_session["configs"]["spark.sql.shuffle.partitions"] == "4"
    assert local_session["configs"]["spark.driver.host"] == "127.0.0.1"
    assert local_session["configs"]["spark.driver.bindAddress"] == "127.0.0.1"
    assert os.environ["PYSPARK_PYTHON"] == sys.executable
    assert os.environ["SPARK_LOCAL_IP"] == "127.0.0.1"


def test_stream_validation_errors(local_spark) -> None:
    empty_df = local_spark.createDataFrame([("not-json",)], ["value"])
    with pytest.raises(ValueError, match="shuffle_partitions"):
        build_spark_session(master="local[2]", include_kafka=False, shuffle_partitions=0)
    with pytest.raises(ValueError, match="window_duration"):
        aggregate_live_windows(parse_kafka_messages(empty_df), window_duration="  ")
    with pytest.raises(ValueError, match="watermark_delay"):
        aggregate_live_windows(parse_kafka_messages(empty_df), watermark_delay="")
    with pytest.raises(ValueError, match="slide_duration"):
        aggregate_live_windows(parse_kafka_messages(empty_df), slide_duration=" ")
    with pytest.raises(ValueError, match="batch_size"):
        write_live_batch(empty_df, 0, batch_size=0)
    with pytest.raises(ValueError, match="available_now"):
        start_live_stream(local_spark, available_now=True, processing_time="5 seconds")
    with pytest.raises(ValueError, match="starting_offsets"):
        start_live_stream(local_spark, starting_offsets="  ")
    with pytest.raises(SystemExit) as exc_info:
        main(["--batch-size", "0"])
    assert exc_info.value.code == 2
    with pytest.raises(SystemExit) as shuffle_exc:
        main(["--shuffle-partitions", "0"])
    assert shuffle_exc.value.code == 2
    with pytest.raises(SystemExit) as conflict_exc:
        main(["--available-now", "--processing-time", "5 seconds"])
    assert conflict_exc.value.code == 2
    with pytest.raises(SystemExit) as slide_exc:
        main(["--slide-duration", "   "])
    assert slide_exc.value.code == 2


def test_structured_streaming_windowing_dedup_and_baseline_update(
    tmp_path, local_spark, isolated_pg_schema
):
    dsn, schema_name = isolated_pg_schema
    input_dir = tmp_path / "kafka_json"
    checkpoint_dir = tmp_path / "checkpoint"
    input_dir.mkdir()

    tx_loc = "2#Texas, United States#US#USTX##31.1#-97.6#TX#33"
    ca_loc = "3#California, United States#US#USCA##36.7#-119.4#CA#10"
    fr_loc = "1#Paris#FR#FR##48.8#2.3#FR#1"

    # Batch 1: TX flood + TX baseline + CA wildfire + duplicate gkg_record_id + non-US + bad JSON.
    batch1_lines = [
        _gkg_payload(
            "r1",
            "2025-12-02T01:02:00+00:00",
            "NATURAL_DISASTER_FLOOD",
            tx_loc,
            source_name="a.com",
        ),
        _gkg_payload(
            "r1",
            "2025-12-02T01:02:00+00:00",
            "NATURAL_DISASTER_FLOOD",
            tx_loc,
            source_name="a.com",
        ),
        _gkg_payload(
            "r2",
            "2025-12-02T01:05:00+00:00",
            "TAX_FNCACT",
            tx_loc,
            source_name="b.com",
        ),
        _gkg_payload(
            "r3",
            "2025-12-02T01:07:00+00:00",
            "NATURAL_DISASTER_WILDFIRE",
            f"{tx_loc};{ca_loc}",
            source_name="c.com",
        ),
        _gkg_payload("r4", "2025-12-02T01:08:00+00:00", "NATURAL_DISASTER_FLOOD", fr_loc),
        "{not-valid-json",
    ]
    (input_dir / "batch1.txt").write_text("\n".join(batch1_lines) + "\n", encoding="utf-8")

    def run_available_now() -> None:
        raw_stream = local_spark.readStream.text(str(input_dir)).withColumnRenamed("value", "value")
        aggregated = aggregate_live_windows(parse_kafka_messages(raw_stream))
        query = (
            aggregated.writeStream.outputMode("update")
            .option("checkpointLocation", str(checkpoint_dir))
            .foreachBatch(
                lambda df, bid: write_live_batch(df, bid, postgres_dsn=dsn, schema_name=schema_name)
            )
            .trigger(availableNow=True)
            .start()
        )
        query.awaitTermination()

    run_available_now()

    day = date(2025, 12, 2)
    win_start = datetime(2025, 12, 2, 1, 0, tzinfo=UTC)
    win_end = datetime(2025, 12, 2, 1, 15, tzinfo=UTC)

    with connect_postgres(dsn) as connection:
        with connection.cursor() as cursor:
            cursor.execute(
                sql.SQL("SET LOCAL search_path TO {}").format(sql.Identifier(schema_name))
            )
        rows = read_live_coverage(connection, day, day)

    by_key = {(r["state"], r["disaster_type"]): r for r in rows}
    assert set(by_key) == {("CA", "wildfire"), ("TX", "flood"), ("TX", "wildfire")}
    assert by_key[("TX", "flood")]["observed_article_count"] == 1
    assert by_key[("TX", "flood")]["baseline_article_count"] == 3
    assert by_key[("TX", "flood")]["observed_source_count"] == 1
    assert by_key[("TX", "flood")]["window_start"] == win_start
    assert by_key[("TX", "flood")]["window_end"] == win_end
    assert by_key[("TX", "wildfire")]["observed_article_count"] == 1
    assert by_key[("TX", "wildfire")]["baseline_article_count"] == 3
    assert by_key[("CA", "wildfire")]["baseline_article_count"] == 1

    # Batch 2 (same checkpoint): non-disaster TX article updates existing baselines.
    batch2_lines = [
        _gkg_payload(
            "r5",
            "2025-12-02T01:10:00+00:00",
            "ECON_STOCKMARKET",
            tx_loc,
            source_name="d.com",
        ),
    ]
    (input_dir / "batch2.txt").write_text("\n".join(batch2_lines) + "\n", encoding="utf-8")

    run_available_now()

    with connect_postgres(dsn) as connection:
        with connection.cursor() as cursor:
            cursor.execute(
                sql.SQL("SET LOCAL search_path TO {}").format(sql.Identifier(schema_name))
            )
        rows_after = read_live_coverage(connection, day, day)

    by_key_after = {(r["state"], r["disaster_type"]): r for r in rows_after}
    assert by_key_after[("TX", "flood")]["observed_article_count"] == 1
    assert by_key_after[("TX", "flood")]["baseline_article_count"] == 4
    assert by_key_after[("TX", "wildfire")]["baseline_article_count"] == 4
    assert by_key_after[("CA", "wildfire")]["baseline_article_count"] == 1

    # Rerunning the same checkpoint with no new files and with a replayed record stays idempotent.
    run_available_now()
    (input_dir / "batch3_replay.txt").write_text(
        _gkg_payload(
            "r1",
            "2025-12-02T01:02:00+00:00",
            "NATURAL_DISASTER_FLOOD",
            tx_loc,
            source_name="a.com",
        )
        + "\n",
        encoding="utf-8",
    )
    run_available_now()

    with connect_postgres(dsn) as connection:
        with connection.cursor() as cursor:
            cursor.execute(
                sql.SQL("SET LOCAL search_path TO {}").format(sql.Identifier(schema_name))
            )
        rows_replayed = read_live_coverage(connection, day, day)

    by_key_replayed = {(r["state"], r["disaster_type"]): r for r in rows_replayed}
    assert by_key_replayed[("TX", "flood")]["observed_article_count"] == 1
    assert by_key_replayed[("TX", "flood")]["baseline_article_count"] == 4


def test_late_data_past_watermark_is_dropped(tmp_path, local_spark, isolated_pg_schema) -> None:
    dsn, schema_name = isolated_pg_schema
    input_dir = tmp_path / "late_data"
    checkpoint_dir = tmp_path / "checkpoint"
    input_dir.mkdir()

    tx_loc = "2#Texas, United States#US#USTX##31.1#-97.6#TX#33"
    # Batch 1 pushes event-time to 03:00Z (1h watermark -> 02:00Z).
    (input_dir / "batch1.txt").write_text(
        "\n".join(
            [
                _gkg_payload("w1", "2025-12-02T01:02:00+00:00", "NATURAL_DISASTER_FLOOD", tx_loc),
                _gkg_payload("w2", "2025-12-02T03:00:00+00:00", "NATURAL_DISASTER_FLOOD", tx_loc),
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    def run_available_now() -> None:
        raw_stream = local_spark.readStream.text(str(input_dir)).withColumnRenamed("value", "value")
        query = (
            aggregate_live_windows(parse_kafka_messages(raw_stream), watermark_delay="1 hour")
            .writeStream.outputMode("update")
            .option("checkpointLocation", str(checkpoint_dir))
            .foreachBatch(
                lambda df, bid: write_live_batch(df, bid, postgres_dsn=dsn, schema_name=schema_name)
            )
            .trigger(availableNow=True)
            .start()
        )
        query.awaitTermination()

    run_available_now()

    # Batch 2 sends a late 01:04Z flood article (behind 02:00Z watermark) and an on-time 02:30Z one.
    (input_dir / "batch2.txt").write_text(
        "\n".join(
            [
                _gkg_payload(
                    "w3_late", "2025-12-02T01:04:00+00:00", "NATURAL_DISASTER_FLOOD", tx_loc
                ),
                _gkg_payload(
                    "w4_ontime", "2025-12-02T02:30:00+00:00", "NATURAL_DISASTER_FLOOD", tx_loc
                ),
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    run_available_now()

    day = date(2025, 12, 2)
    with connect_postgres(dsn) as connection:
        with connection.cursor() as cursor:
            cursor.execute(
                sql.SQL("SET LOCAL search_path TO {}").format(sql.Identifier(schema_name))
            )
        rows = read_live_coverage(connection, day, day, state="TX")

    counts_by_window = {row["window_start"]: row["observed_article_count"] for row in rows}
    assert counts_by_window == {
        datetime(2025, 12, 2, 1, 0, tzinfo=UTC): 1,
        datetime(2025, 12, 2, 2, 30, tzinfo=UTC): 1,
        datetime(2025, 12, 2, 3, 0, tzinfo=UTC): 1,
    }


def test_live_coverage_utc_midnight_window_date(tmp_path, local_spark, isolated_pg_schema) -> None:
    dsn, schema_name = isolated_pg_schema
    input_dir = tmp_path / "utc_midnight"
    checkpoint_dir = tmp_path / "checkpoint"
    input_dir.mkdir()

    tx_loc = "2#Texas, United States#US#USTX##31.1#-97.6#TX#33"
    # 2025-12-03T04:55:00Z is 2025-12-02 in US/Eastern; Postgres requires UTC window_start date.
    lines = [
        _gkg_payload(
            "utc1",
            "2025-12-02T23:55:00-05:00",
            "NATURAL_DISASTER_TORNADO",
            tx_loc,
            source_name="wfaa.com",
        ),
        _gkg_payload(
            "utc2",
            "2025-12-03T04:58:00+00:00",
            "ECON_STOCKMARKET",
            tx_loc,
            source_name="texastribune.org",
        ),
    ]
    (input_dir / "midnight.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")

    raw_stream = local_spark.readStream.text(str(input_dir)).withColumnRenamed("value", "value")
    query = (
        aggregate_live_windows(parse_kafka_messages(raw_stream))
        .writeStream.outputMode("update")
        .option("checkpointLocation", str(checkpoint_dir))
        .foreachBatch(
            lambda df, bid: write_live_batch(df, bid, postgres_dsn=dsn, schema_name=schema_name)
        )
        .trigger(availableNow=True)
        .start()
    )
    query.awaitTermination()

    utc_day = date(2025, 12, 3)
    with connect_postgres(dsn) as connection:
        with connection.cursor() as cursor:
            cursor.execute(
                sql.SQL("SET LOCAL search_path TO {}").format(sql.Identifier(schema_name))
            )
        rows = read_live_coverage(connection, utc_day, utc_day, state="TX")

    assert len(rows) == 1
    assert rows[0]["coverage_date"] == utc_day
    assert rows[0]["disaster_type"] == "tornado"
    assert rows[0]["window_start"] == datetime(2025, 12, 3, 4, 45, tzinfo=UTC)
    assert rows[0]["observed_article_count"] == 1
    assert rows[0]["baseline_article_count"] == 2
    assert rows[0]["observed_source_count"] == 1


def _same_url_payloads() -> list[str]:
    tx_loc = "2#Texas, United States#US#USTX##31.1#-97.6#TX#33"
    ca_loc = "3#California, United States#US#USCA##36.7#-119.4#CA#10"
    shared_url = "https://news.example.org/flood-story"
    return [
        # Two GKG records (different IDs) for one article URL, both tagged flood in TX.
        _gkg_payload(
            "u1", "2025-12-02T01:02:00+00:00", "NATURAL_DISASTER_FLOOD", tx_loc, url=shared_url
        ),
        _gkg_payload(
            "u2",
            "2025-12-02T01:03:00+00:00",
            "NATURAL_DISASTER_FLOOD",
            tx_loc,
            url=f"  {shared_url} ",
        ),
        # A third record for the same URL with different annotations (wildfire, TX + CA):
        # its hazards and states must still be counted, but the URL only once per bucket.
        _gkg_payload(
            "u3",
            "2025-12-02T01:04:00+00:00",
            "NATURAL_DISASTER_WILDFIRE",
            f"{tx_loc};{ca_loc}",
            url=shared_url,
        ),
        # One unrelated TX article in the same window.
        _gkg_payload(
            "u4",
            "2025-12-02T01:05:00+00:00",
            "TAX_FNCACT",
            tx_loc,
            url="https://other.example.org/budget",
        ),
    ]


_SAME_URL_EXPECTED = {
    ("TX", "__BASELINE__"): 2,
    ("TX", "flood"): 1,
    ("TX", "wildfire"): 1,
    ("CA", "__BASELINE__"): 1,
    ("CA", "wildfire"): 1,
}


def test_same_url_different_ids_counted_once_like_batch(local_spark) -> None:
    raw_df = local_spark.createDataFrame([(line,) for line in _same_url_payloads()], ["value"])
    agg = aggregate_live_windows(parse_kafka_messages(raw_df)).collect()
    counts = {(row.state, row.disaster_type): row.observed_article_count for row in agg}
    assert counts == _SAME_URL_EXPECTED


def test_same_url_different_ids_counted_once_in_streaming(tmp_path, local_spark) -> None:
    input_dir = tmp_path / "kafka_json"
    input_dir.mkdir()
    lines = _same_url_payloads()
    # Split across two micro-batches so dedup state must persist in the checkpoint.
    (input_dir / "batch1.txt").write_text("\n".join(lines[:1]) + "\n", encoding="utf-8")
    collected: dict[tuple[str, str], int] = {}

    def run_available_now() -> None:
        raw_stream = local_spark.readStream.text(str(input_dir))
        query = (
            aggregate_live_windows(parse_kafka_messages(raw_stream))
            .writeStream.outputMode("update")
            .option("checkpointLocation", str(tmp_path / "checkpoint"))
            .foreachBatch(
                lambda df, _bid: collected.update(
                    {(r.state, r.disaster_type): r.observed_article_count for r in df.collect()}
                )
            )
            .trigger(availableNow=True)
            .start()
        )
        query.awaitTermination()

    run_available_now()
    (input_dir / "batch2.txt").write_text("\n".join(lines[1:]) + "\n", encoding="utf-8")
    run_available_now()
    assert collected == _SAME_URL_EXPECTED


@pytest.mark.parametrize(
    ("root", "expected"),
    [
        ("hdfs://namenode:8020/news", "hdfs://namenode:8020/news/checkpoints/gdelt_stream"),
        ("gs://bucket/news/", "gs://bucket/news/checkpoints/gdelt_stream"),
        ("./data", "data/checkpoints/gdelt_stream"),
    ],
)
def test_default_checkpoint_location_preserves_uri_schemes(monkeypatch, root, expected) -> None:
    from news_and_bias.stream.handler import default_checkpoint_location

    monkeypatch.delenv("SPARK_CHECKPOINT_DIR", raising=False)
    monkeypatch.setenv("DATA_ROOT", root)
    assert default_checkpoint_location() == expected
    monkeypatch.setenv("SPARK_CHECKPOINT_DIR", "/explicit/ckpt")
    assert default_checkpoint_location() == "/explicit/ckpt"


_TX_LOC = "2#Texas, United States#US#USTX##31.1#-97.6#TX#33"


def _run_to_postgres(local_spark, input_dir, checkpoint_dir, dsn, schema_name):
    baseline_cache: dict = {}

    def run() -> None:
        query = (
            aggregate_live_windows(
                parse_kafka_messages(local_spark.readStream.text(str(input_dir)))
            )
            .writeStream.outputMode("update")
            .option("checkpointLocation", str(checkpoint_dir))
            .foreachBatch(
                lambda df, bid: write_live_batch(
                    df,
                    bid,
                    postgres_dsn=dsn,
                    schema_name=schema_name,
                    baseline_cache=baseline_cache,
                )
            )
            .trigger(availableNow=True)
            .start()
        )
        query.awaitTermination()

    return run


def _tx_rows(dsn, schema_name, day):
    with connect_postgres(dsn) as connection:
        with connection.cursor() as cursor:
            cursor.execute(
                sql.SQL("SET LOCAL search_path TO {}").format(sql.Identifier(schema_name))
            )
        return {
            row["disaster_type"]: (row["observed_article_count"], row["baseline_article_count"])
            for row in read_live_coverage(connection, day, day, state="TX")
        }


@pytest.mark.parametrize("use_cache", [True, False])
def test_hazard_only_update_keeps_window_baseline(
    tmp_path, local_spark, isolated_pg_schema, use_cache
) -> None:
    """Siva's PR 7 repro: a new hazard tag on a known URL must not NULL the baseline."""
    dsn, schema_name = isolated_pg_schema
    input_dir = tmp_path / "in"
    input_dir.mkdir()
    flood = "NATURAL_DISASTER_FLOOD"
    (input_dir / "batch1.txt").write_text(
        "\n".join(
            [
                _gkg_payload("a", "2025-12-02T01:02:00+00:00", flood, _TX_LOC, url="https://x.org/a"),
                _gkg_payload("b", "2025-12-02T01:03:00+00:00", "TAX_FNCACT", _TX_LOC,
                             url="https://x.org/b"),
            ]
        )
        + "\n",
        encoding="utf-8",
    )  # fmt: skip
    run = _run_to_postgres(local_spark, input_dir, tmp_path / "ckpt", dsn, schema_name)
    run()
    day = date(2025, 12, 2)
    assert _tx_rows(dsn, schema_name, day) == {"flood": (1, 2)}

    # Batch 2: a new GKG ID for URL b, now tagged flood and wildfire. Only hazard rows change.
    (input_dir / "batch2.txt").write_text(
        _gkg_payload(
            "b2",
            "2025-12-02T01:06:00+00:00",
            f"{flood};NATURAL_DISASTER_WILDFIRE",
            _TX_LOC,
            url="https://x.org/b",
        )
        + "\n",
        encoding="utf-8",
    )
    if not use_cache:
        # A restarted stream has an empty cache and must recover the baseline from Postgres.
        run = _run_to_postgres(local_spark, input_dir, tmp_path / "ckpt", dsn, schema_name)
    run()
    assert _tx_rows(dsn, schema_name, day) == {"flood": (2, 2), "wildfire": (1, 2)}


def test_recover_baselines_batches_keys_and_keeps_windows_separate(isolated_pg_schema):
    from contextlib import contextmanager

    from news_and_bias.serving.postgres import upsert_live_coverage

    dsn, schema_name = isolated_pg_schema
    start = datetime(2025, 7, 5, 23, 45, tzinfo=UTC)
    keys = {
        ("TX", start + timedelta(minutes=15 * i), start + timedelta(minutes=15 * (i + 1)))
        for i in range(1001)
    }
    rows = [
        {
            "state": state,
            "coverage_date": begin.date(),
            "disaster_type": "flood",
            "window_start": begin,
            "window_end": end,
            "observed_article_count": 1,
            "baseline_article_count": i,
        }
        for i, (state, begin, end) in enumerate(sorted(keys))
    ]
    # A county's much larger count must not replace its state's baseline.
    rows.append(rows[0] | {"county_fips": "48265", "baseline_article_count": 999999})
    calls = []
    with connect_postgres(dsn) as connection:
        connection.execute(
            sql.SQL("SET LOCAL search_path TO {}").format(sql.Identifier(schema_name))
        )
        upsert_live_coverage(connection, rows)

        class CountedConnection:
            @contextmanager
            def cursor(self):
                with connection.cursor() as cursor:

                    class CountedCursor:
                        def execute(self, query, params):
                            calls.append(len(params[0]))
                            cursor.execute(query, params)

                        def fetchall(self):
                            return cursor.fetchall()

                    yield CountedCursor()

        found = _stored_baselines(CountedConnection(), keys)
        assert sorted(calls) == [1, 1000]
        assert found == {key: i for i, key in enumerate(sorted(keys))}
        assert _stored_baselines(CountedConnection(), set()) == {}
        assert len(calls) == 2


def test_url_fragments_count_as_one_article_like_batch(local_spark) -> None:
    """Siva's PR 7 repro: #one and #two are the same article, as in parse_gkg_article."""
    from news_and_bias.stream.handler import normalize_article_url

    assert normalize_article_url(" https://example.org/flood#one ") == "https://example.org/flood"
    assert normalize_article_url("") is None and normalize_article_url(None) is None
    flood = "NATURAL_DISASTER_FLOOD"
    lines = [
        _gkg_payload("f1", "2025-12-02T01:02:00+00:00", flood, _TX_LOC,
                     url="https://example.org/flood#one"),
        _gkg_payload("f2", "2025-12-02T01:03:00+00:00", flood, _TX_LOC,
                     url="https://example.org/flood#two"),
        _gkg_payload("o1", "2025-12-02T01:04:00+00:00", "TAX_FNCACT", _TX_LOC,
                     url="https://example.org/other"),
    ]  # fmt: skip
    raw_df = local_spark.createDataFrame([(line,) for line in lines], ["value"])
    counts = {
        (row.state, row.disaster_type): row.observed_article_count
        for row in aggregate_live_windows(parse_kafka_messages(raw_df)).collect()
    }
    assert counts == {("TX", "flood"): 1, ("TX", "__BASELINE__"): 2}

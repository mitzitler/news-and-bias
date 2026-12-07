"""Atomically load a complete batch date range using the Bundle 1 serving contract."""

import os
import sys
from argparse import ArgumentParser
from datetime import date

from psycopg import sql
from pyspark.sql import SparkSession


def load_batch(
    spark, path: str, start: date, end: date, *, dsn: str | None = None
) -> tuple[int, int]:
    # Bundle 1 owns the schema and connection; keep this PR independent until it merges.
    from news_and_bias.serving.postgres import (
        HISTORICAL_DAILY_COLUMNS,
        HISTORICAL_FOLLOWUP_COLUMNS,
        connect_postgres,
    )

    if end < start:
        raise ValueError("end must be on or after start")
    daily = spark.read.parquet(f"{path.rstrip('/')}/daily")
    followup = spark.read.parquet(f"{path.rstrip('/')}/followup")
    datasets = (
        ("historical_daily", daily, HISTORICAL_DAILY_COLUMNS, "coverage_date"),
        ("historical_followup", followup, HISTORICAL_FOLLOWUP_COLUMNS, "event_start_date"),
    )
    for table, frame, columns, _ in datasets:
        if set(frame.columns) != set(columns):
            raise ValueError(f"{table} must have exactly the serving contract columns")

    written = []
    with connect_postgres(dsn) as connection:
        with connection.cursor() as cursor:
            # Serialize batch reloads, including empty ranges; stream tables are unaffected.
            cursor.execute("LOCK TABLE historical_daily, historical_followup IN EXCLUSIVE MODE")
            for table, frame, columns, range_column in datasets:
                cursor.execute(
                    sql.SQL("DELETE FROM {} WHERE {} BETWEEN %s AND %s").format(
                        sql.Identifier(table), sql.Identifier(range_column)
                    ),
                    (start, end),
                )
                count = 0
                statement = sql.SQL("COPY {} ({}) FROM STDIN").format(
                    sql.Identifier(table), sql.SQL(", ").join(map(sql.Identifier, columns))
                )
                with cursor.copy(statement) as copy:
                    for row in frame.select(*columns).toLocalIterator():
                        row_date = row[range_column]
                        if row_date is None or not start <= row_date <= end:
                            raise ValueError(f"{table} {range_column} is outside [{start}, {end}]")
                        if table == "historical_followup" and not 0 <= row.coverage_lag_days <= 14:
                            raise ValueError("Follow-up lag must be between 0 and 14")
                        copy.write_row(tuple(row))
                        count += 1
                written.append(count)
    return tuple(written)


def main() -> None:
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, help="Directory containing daily/ and followup/")
    parser.add_argument("--start", required=True, type=date.fromisoformat)
    parser.add_argument("--end", required=True, type=date.fromisoformat)
    args = parser.parse_args()
    if args.end < args.start:
        parser.error("--end must be on or after --start")
    os.environ.setdefault("PYSPARK_PYTHON", sys.executable)
    spark = (
        SparkSession.builder.appName("Load historical batch coverage")
        .config("spark.sql.session.timeZone", "UTC")
        .getOrCreate()
    )
    try:
        daily, followup = load_batch(spark, args.input, args.start, args.end)
        print(f"Loaded {daily} daily and {followup} follow-up rows in one transaction.")
    finally:
        spark.stop()


if __name__ == "__main__":
    main()

"""Postgres writes and reads for the batch, stream, and dashboard."""

import os
import re
from argparse import ArgumentParser
from collections.abc import Iterable, Mapping
from datetime import date
from itertools import islice
from pathlib import Path
from typing import Any

import psycopg
from dotenv import load_dotenv
from psycopg import sql
from psycopg.rows import dict_row

HISTORICAL_COLUMNS = (
    "state",
    "coverage_date",
    "disaster_type",
    "event_start_date",
    "coverage_lag_days",
    "noaa_event_count",
    "property_damage_usd",
    "crop_damage_usd",
    "deaths",
    "injuries",
    "observed_article_count",
    "article_count",
    "observed_source_count",
    "baseline_article_count",
    "gkg_files_received",
    "gkg_day_complete",
    "county_fips",
    "county_name",
    "observed_baseline_article_count",
)
LIVE_COLUMNS = (
    "state",
    "coverage_date",
    "disaster_type",
    "window_start",
    "window_end",
    "observed_article_count",
    "baseline_article_count",
    "observed_source_count",
    "county_fips",
    "county_name",
)
SCORE_COLUMNS = (
    "state",
    "coverage_date",
    "disaster_type",
    "source",
    "model_version",
    "predicted_article_count",
    "observed_article_count",
    "baseline_article_count",
    "county_fips",
    "county_name",
)

TABLES = {
    "historical_coverage": (
        HISTORICAL_COLUMNS,
        ("state", "county_fips", "coverage_date", "disaster_type", "event_start_date"),
    ),
    "live_coverage": (
        LIVE_COLUMNS,
        ("state", "county_fips", "coverage_date", "disaster_type", "window_start", "window_end"),
    ),
    "coverage_scores": (
        SCORE_COLUMNS,
        ("state", "county_fips", "coverage_date", "disaster_type", "source", "model_version"),
    ),
}


def connectPostgres(dsn: str | None = None) -> psycopg.Connection:
    load_dotenv()
    connectionString = dsn or os.environ["POSTGRES_URL"]
    return psycopg.connect(connectionString, row_factory=dict_row)


def initializePostgres(connection: psycopg.Connection, schemaPath: Path | None = None) -> None:
    schemaPath = schemaPath or Path(__file__).resolve().parents[3] / "sql/postgres_schema.sql"
    with connection.cursor() as cursor:
        cursor.execute(schemaPath.read_text(encoding="utf-8"), prepare=False)
        for migrationPath in sorted((schemaPath.parent / "migrations").glob("*.sql")):
            cursor.execute(migrationPath.read_text(encoding="utf-8"), prepare=False)


def _rowMapping(row: Mapping[str, Any] | Any) -> Mapping[str, Any]:
    if isinstance(row, Mapping):
        return row
    return row.asDict(recursive=False)


def _validateCounty(countyFips: str | None) -> None:
    if countyFips is not None and (
        not isinstance(countyFips, str) or re.fullmatch(r"[0-9]{5}", countyFips) is None
    ):
        raise ValueError("county_fips must be a five-digit string, including leading zeros")


def _prepareRow(tableName: str, row: Mapping[str, Any] | Any) -> tuple[Any, ...]:
    values = dict(_rowMapping(row))
    aliases = {"disaster_type": "hazard"}
    if tableName == "historical_coverage":
        aliases.update(
            coverage_lag_days="lag_days",
            baseline_article_count="total_article_count",
            observed_baseline_article_count="observed_total_article_count",
        )
    for targetColumn, sourceColumn in aliases.items():
        if sourceColumn not in values:
            continue
        if targetColumn in values and values[targetColumn] != values[sourceColumn]:
            if targetColumn != "disaster_type" or (
                str(values[targetColumn]).casefold() != str(values[sourceColumn]).casefold()
            ):
                raise ValueError(f"Conflicting {targetColumn} and {sourceColumn}")
        values.setdefault(targetColumn, values[sourceColumn])
    if str(values.get("disaster_type", "")).casefold() == "flood":
        values["disaster_type"] = "Flood"
    countyFips = values.get("county_fips")
    _validateCounty(countyFips)
    if countyFips is not None:
        if values.get("cz_type", "C") != "C":
            raise ValueError("Forecast-zone and marine identifiers are not county FIPS")
        values.setdefault("county_name", values.get("cz_name"))
    elif values.get("county_name") is not None:
        raise ValueError("county_name requires county_fips")
    if tableName == "historical_coverage":
        values.setdefault("disaster_type", "Flood")
        values.setdefault("noaa_event_count", values.get("noaa_flood_records", 0))
        values.setdefault("gkg_day_complete", False)
    columns, keyColumns = TABLES[tableName]
    requiredKeys = [
        column for column in keyColumns if column not in {"event_start_date", "county_fips"}
    ]
    missing = [column for column in requiredKeys if values.get(column) is None]
    if missing:
        raise ValueError(f"Missing {tableName} key columns: {', '.join(missing)}")
    return tuple(values.get(column) for column in columns)


def _upsertRows(
    connection: psycopg.Connection,
    tableName: str,
    rows: Iterable[Mapping[str, Any] | Any],
    batchSize: int = 1000,
) -> int:
    if batchSize < 1:
        raise ValueError("batchSize must be positive")
    columns, keyColumns = TABLES[tableName]
    updateColumns = [column for column in columns if column not in keyColumns]
    statement = sql.SQL(
        "INSERT INTO {} ({}) VALUES ({}) ON CONFLICT ({}) DO UPDATE SET {}, {} = now()"
    ).format(
        sql.Identifier(tableName),
        sql.SQL(", ").join(map(sql.Identifier, columns)),
        sql.SQL(", ").join(sql.Placeholder() for _ in columns),
        sql.SQL(", ").join(map(sql.Identifier, keyColumns)),
        sql.SQL(", ").join(
            sql.SQL("{} = EXCLUDED.{}").format(sql.Identifier(column), sql.Identifier(column))
            for column in updateColumns
        ),
        sql.Identifier("scored_at" if tableName == "coverage_scores" else "updated_at"),
    )
    rowIterator = iter(rows)
    written = 0
    with connection.cursor() as cursor:
        while batch := list(islice(rowIterator, batchSize)):
            cursor.executemany(statement, [_prepareRow(tableName, row) for row in batch])
            written += len(batch)
    return written


def upsertHistoricalCoverage(
    connection: psycopg.Connection,
    rows: Iterable[Mapping[str, Any] | Any],
    batchSize: int = 1000,
) -> int:
    return _upsertRows(connection, "historical_coverage", rows, batchSize)


def upsertLiveCoverage(
    connection: psycopg.Connection,
    rows: Iterable[Mapping[str, Any] | Any],
    batchSize: int = 1000,
) -> int:
    # Each stream update replaces its window total, so replaying a batch is safe.
    return _upsertRows(connection, "live_coverage", rows, batchSize)


def upsertCoverageScores(
    connection: psycopg.Connection,
    rows: Iterable[Mapping[str, Any] | Any],
    batchSize: int = 1000,
) -> int:
    return _upsertRows(connection, "coverage_scores", rows, batchSize)


def _readCoverage(
    connection: psycopg.Connection,
    tableName: str,
    startDate: date,
    endDate: date,
    state: str | None,
    limit: int,
    countyFips: str | None,
    geography: str | None,
) -> list[dict[str, Any]]:
    if startDate > endDate:
        raise ValueError("startDate must be on or before endDate")
    if limit < 1:
        raise ValueError("limit must be positive")
    _validateCounty(countyFips)
    geography = geography or ("county" if countyFips is not None else "state")
    if geography not in {"state", "county", "all"}:
        raise ValueError("geography must be state, county, or all")
    if geography == "state" and countyFips is not None:
        raise ValueError("countyFips cannot be combined with geography=state")
    filters = []
    params = [startDate, endDate]
    if state is not None:
        filters.append(sql.SQL(" AND state = %s"))
        params.append(state)
    if countyFips is not None:
        filters.append(sql.SQL(" AND county_fips = %s"))
        params.append(countyFips)
    elif geography != "all":
        filters.append(
            sql.SQL(" AND county_fips IS NULL")
            if geography == "state"
            else sql.SQL(" AND county_fips IS NOT NULL")
        )
    statement = sql.SQL(
        "SELECT * FROM {} WHERE coverage_date BETWEEN %s AND %s{} "
        "ORDER BY coverage_date DESC, {} LIMIT %s"
    ).format(
        sql.Identifier(tableName),
        sql.SQL("").join(filters),
        sql.SQL(", ").join(
            sql.Identifier(column) for column in TABLES[tableName][1] if column != "coverage_date"
        ),
    )
    params.append(limit)
    with connection.cursor() as cursor:
        cursor.execute(statement, params)
        return cursor.fetchall()


def readHistoricalCoverage(
    connection: psycopg.Connection,
    startDate: date,
    endDate: date,
    state: str | None = None,
    limit: int = 1000,
    *,
    countyFips: str | None = None,
    geography: str | None = None,
) -> list[dict[str, Any]]:
    return _readCoverage(
        connection, "historical_coverage", startDate, endDate, state, limit, countyFips, geography
    )


def readLiveCoverage(
    connection: psycopg.Connection,
    startDate: date,
    endDate: date,
    state: str | None = None,
    limit: int = 1000,
    *,
    countyFips: str | None = None,
    geography: str | None = None,
) -> list[dict[str, Any]]:
    return _readCoverage(
        connection, "live_coverage", startDate, endDate, state, limit, countyFips, geography
    )


def readCoverageScores(
    connection: psycopg.Connection,
    startDate: date,
    endDate: date,
    state: str | None = None,
    limit: int = 1000,
    *,
    countyFips: str | None = None,
    geography: str | None = None,
) -> list[dict[str, Any]]:
    return _readCoverage(
        connection, "coverage_scores", startDate, endDate, state, limit, countyFips, geography
    )


def main() -> None:
    parser = ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    initParser = commands.add_parser("init", help="Create the serving tables without deleting data")
    initParser.add_argument(
        "--schema", dest="schemaPath", type=Path, help="Path to postgres_schema.sql"
    )
    loadParser = commands.add_parser("load-historical", help="Upsert a joined Parquet directory")
    loadParser.add_argument(
        "--input", dest="inputPath", required=True, help="Joined historical Parquet path"
    )
    loadParser.add_argument("--batch-size", dest="batchSize", type=int, default=1000)
    args = parser.parse_args()
    if args.command == "load-historical" and args.batchSize < 1:
        parser.error("--batch-size must be positive")

    if args.command == "init":
        with connectPostgres() as connection:
            initializePostgres(connection, args.schemaPath)
        print("Postgres serving tables are ready.")
        return

    from pyspark.sql import SparkSession

    spark = (
        SparkSession.builder.appName("Load historical coverage into Postgres")
        .config("spark.sql.session.timeZone", "UTC")
        .getOrCreate()
    )
    try:
        historicalRows = spark.read.parquet(args.inputPath)
        with connectPostgres() as connection:
            # Stream partitions to the writer instead of collecting the whole table.
            written = upsertHistoricalCoverage(
                connection, historicalRows.toLocalIterator(), args.batchSize
            )
        print(f"Upserted {written} historical coverage rows.")
    finally:
        spark.stop()


if __name__ == "__main__":
    main()

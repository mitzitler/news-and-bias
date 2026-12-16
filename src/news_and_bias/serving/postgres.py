"""Postgres writes and reads for the batch, stream, and dashboard."""

import os
import re
from argparse import ArgumentParser
from collections.abc import Iterable, Mapping, Sequence
from datetime import date
from itertools import islice
from pathlib import Path
from typing import Any

import psycopg
from dotenv import load_dotenv
from psycopg import sql
from psycopg.rows import dict_row

HISTORICAL_DAILY_COLUMNS = (
    "state",
    "county_fips",
    "county_name",
    "coverage_date",
    "disaster_type",
    "within_noaa_window",
    "noaa_event_count",
    "noaa_event_types",
    "property_damage_usd",
    "crop_damage_usd",
    "deaths",
    "injuries",
    "observed_article_count",
    "article_count",
    "observed_source_count",
    "baseline_article_count",
    "observed_baseline_article_count",
    "high_confidence_article_count",
    "gkg_files_received",
    "gkg_day_complete",
)
HISTORICAL_FOLLOWUP_COLUMNS = (
    "state",
    "county_fips",
    "county_name",
    "coverage_date",
    "disaster_type",
    "event_start_date",
    "coverage_lag_days",
    "noaa_event_count",
    "noaa_event_types",
    "property_damage_usd",
    "crop_damage_usd",
    "deaths",
    "injuries",
    "observed_article_count",
    "article_count",
    "observed_source_count",
    "baseline_article_count",
    "observed_baseline_article_count",
    "high_confidence_article_count",
    "gkg_files_received",
    "gkg_day_complete",
)
HISTORICAL_BASELINE_COLUMNS = (
    "state",
    "county_fips",
    "coverage_date",
    "baseline_article_count",
    "observed_baseline_article_count",
    "gkg_files_received",
    "gkg_day_complete",
)
LIVE_COLUMNS = (
    "state",
    "county_fips",
    "county_name",
    "coverage_date",
    "disaster_type",
    "window_start",
    "window_end",
    "observed_article_count",
    "baseline_article_count",
    "observed_source_count",
    "high_confidence_article_count",
)
LIVE_BASELINE_COLUMNS = (
    "state",
    "coverage_date",
    "window_start",
    "window_end",
    "baseline_article_count",
)
SCORE_COLUMNS = (
    "state",
    "county_fips",
    "county_name",
    "coverage_date",
    "disaster_type",
    "source",
    "model_version",
    "predicted_article_count",
    "observed_article_count",
    "baseline_article_count",
)

TABLE_SPECS: dict[str, tuple[tuple[str, ...], tuple[str, ...], tuple[str, ...], dict[str, Any]]] = {
    "historical_daily": (
        HISTORICAL_DAILY_COLUMNS,
        ("state", "county_fips", "coverage_date", "disaster_type"),
        ("state", "coverage_date", "disaster_type"),
        {
            "within_noaa_window": False,
            "noaa_event_count": 0,
            "noaa_event_types": [],
            "gkg_day_complete": False,
        },
    ),
    "historical_followup": (
        HISTORICAL_FOLLOWUP_COLUMNS,
        ("state", "county_fips", "coverage_date", "disaster_type", "event_start_date"),
        ("state", "coverage_date", "disaster_type", "event_start_date", "coverage_lag_days"),
        {
            "noaa_event_count": 0,
            "noaa_event_types": [],
            "gkg_day_complete": False,
        },
    ),
    "historical_baseline": (
        HISTORICAL_BASELINE_COLUMNS,
        ("state", "county_fips", "coverage_date"),
        ("state", "coverage_date"),
        {"gkg_day_complete": False},
    ),
    "live_coverage": (
        LIVE_COLUMNS,
        ("state", "county_fips", "coverage_date", "disaster_type", "window_start", "window_end"),
        (
            "state",
            "coverage_date",
            "disaster_type",
            "window_start",
            "window_end",
            "observed_article_count",
        ),
        {},
    ),
    "live_baseline": (
        LIVE_BASELINE_COLUMNS,
        ("state", "window_start", "window_end"),
        LIVE_BASELINE_COLUMNS,
        {},
    ),
    "coverage_scores": (
        SCORE_COLUMNS,
        ("state", "county_fips", "coverage_date", "disaster_type", "source", "model_version"),
        (
            "state",
            "coverage_date",
            "disaster_type",
            "source",
            "model_version",
            "predicted_article_count",
        ),
        {},
    ),
}


def connect_postgres(dsn: str | None = None) -> psycopg.Connection:
    load_dotenv()
    connection_string = dsn or os.environ["POSTGRES_URL"]
    return psycopg.connect(connection_string, row_factory=dict_row)


def initialize_postgres(connection: psycopg.Connection, schema_path: Path | None = None) -> None:
    schema_path = schema_path or Path(__file__).resolve().parents[3] / "sql/postgres_schema.sql"
    with connection.cursor() as cursor:
        cursor.execute(schema_path.read_text(encoding="utf-8"), prepare=False)


def _row_mapping(row: Mapping[str, Any] | Any) -> Mapping[str, Any]:
    if isinstance(row, Mapping):
        return row
    return row.asDict(recursive=False)


def _validate_county(county_fips: str | None) -> None:
    if county_fips is not None and (
        not isinstance(county_fips, str) or re.fullmatch(r"[0-9]{5}", county_fips) is None
    ):
        raise ValueError("county_fips must be a five-digit string, including leading zeros")


def _coalesce_none(values: dict[str, Any], key: str, default: Any) -> None:
    if values.get(key) is None:
        values[key] = list(default) if isinstance(default, list) else default


def _prepare_row(table_name: str, row: Mapping[str, Any] | Any) -> tuple[Any, ...]:
    columns, _, required_columns, defaults = TABLE_SPECS[table_name]
    values = dict(_row_mapping(row))
    unknown = sorted(set(values) - set(columns))
    if unknown:
        raise ValueError(f"Unknown {table_name} columns: {', '.join(unknown)}")

    for key, default in defaults.items():
        _coalesce_none(values, key, default)

    disaster_type = values.get("disaster_type")
    if disaster_type is not None and (
        not isinstance(disaster_type, str) or not disaster_type.strip()
    ):
        raise ValueError("disaster_type must be a non-empty string")
    if disaster_type is not None and disaster_type != disaster_type.lower():
        raise ValueError(f"disaster_type must be a lowercase hazards.py key, got {disaster_type!r}")

    county_fips = values.get("county_fips")
    _validate_county(county_fips)
    if county_fips is None and values.get("county_name") is not None:
        raise ValueError("county_name requires county_fips")

    if "noaa_event_types" in values:
        event_types = values["noaa_event_types"]
        if (
            isinstance(event_types, str | bytes)
            or not isinstance(event_types, Sequence)
            or any(not isinstance(item, str) for item in event_types)
        ):
            raise ValueError("noaa_event_types must be a sequence of strings")
        values["noaa_event_types"] = list(event_types)

    missing = [column for column in required_columns if values.get(column) is None]
    if missing:
        raise ValueError(f"Missing {table_name} required columns: {', '.join(missing)}")

    return tuple(values.get(column) for column in columns)


def _upsert_rows(
    connection: psycopg.Connection,
    table_name: str,
    rows: Iterable[Mapping[str, Any] | Any],
    batch_size: int = 1000,
) -> int:
    if batch_size < 1:
        raise ValueError("batch_size must be positive")
    columns, key_columns, _, _ = TABLE_SPECS[table_name]
    update_columns = [column for column in columns if column not in key_columns]
    statement = sql.SQL(
        "INSERT INTO {} ({}) VALUES ({}) ON CONFLICT ({}) DO UPDATE SET {}, {} = now()"
    ).format(
        sql.Identifier(table_name),
        sql.SQL(", ").join(map(sql.Identifier, columns)),
        sql.SQL(", ").join(sql.Placeholder() for _ in columns),
        sql.SQL(", ").join(map(sql.Identifier, key_columns)),
        sql.SQL(", ").join(
            sql.SQL("{} = EXCLUDED.{}").format(sql.Identifier(column), sql.Identifier(column))
            for column in update_columns
        ),
        sql.Identifier("scored_at" if table_name == "coverage_scores" else "updated_at"),
    )
    row_iterator = iter(rows)
    written = 0
    with connection.cursor() as cursor:
        while batch := list(islice(row_iterator, batch_size)):
            cursor.executemany(statement, [_prepare_row(table_name, row) for row in batch])
            written += len(batch)
    return written


def _replace_historical_table(
    connection: psycopg.Connection,
    table_name: str,
    rows: Iterable[Mapping[str, Any] | Any],
    batch_size: int = 1000,
    *,
    start_date: date | None = None,
    end_date: date | None = None,
) -> int:
    if batch_size < 1:
        raise ValueError("batch_size must be positive")
    if (start_date is None) != (end_date is None):
        raise ValueError("start_date and end_date must be provided together")

    columns = TABLE_SPECS[table_name][0]
    range_column = "event_start_date" if table_name == "historical_followup" else "coverage_date"
    date_index = columns.index(range_column)
    insert_sql = sql.SQL("INSERT INTO {} ({}) VALUES ({})").format(
        sql.Identifier(table_name),
        sql.SQL(", ").join(map(sql.Identifier, columns)),
        sql.SQL(", ").join(sql.Placeholder() for _ in columns),
    )
    delete_sql = sql.SQL("DELETE FROM {} WHERE {} BETWEEN %s AND %s").format(
        sql.Identifier(table_name),
        sql.Identifier(range_column),
    )

    if start_date is not None and end_date is not None:
        if start_date > end_date:
            raise ValueError("start_date must be on or before end_date")
        written = 0
        row_iterator = iter(rows)
        with connection.cursor() as cursor:
            cursor.execute(delete_sql, (start_date, end_date))
            while batch := list(islice(row_iterator, batch_size)):
                prepared_batch = []
                for row in batch:
                    prepared = _prepare_row(table_name, row)
                    row_date = prepared[date_index]
                    if not (start_date <= row_date <= end_date):
                        raise ValueError(
                            f"Row {range_column} {row_date} outside [{start_date}, {end_date}]"
                        )
                    prepared_batch.append(prepared)
                cursor.executemany(insert_sql, prepared_batch)
                written += len(prepared_batch)
        return written

    # Without explicit bounds, stream rows into a temporary staging table in batches, read the
    # range from it, then replace that range, so a large load never sits in Python memory.
    staging = sql.Identifier(f"_staging_{table_name}")
    column_list = sql.SQL(", ").join(map(sql.Identifier, columns))
    written = 0
    row_iterator = iter(rows)
    with connection.cursor() as cursor:
        cursor.execute(sql.SQL("DROP TABLE IF EXISTS {}").format(staging))
        cursor.execute(
            sql.SQL(
                "CREATE TEMPORARY TABLE {} ON COMMIT DROP AS SELECT {} FROM {} WITH NO DATA"
            ).format(staging, column_list, sql.Identifier(table_name))
        )
        stage_sql = sql.SQL("INSERT INTO {} ({}) VALUES ({})").format(
            staging, column_list, sql.SQL(", ").join(sql.Placeholder() for _ in columns)
        )
        while batch := list(islice(row_iterator, batch_size)):
            cursor.executemany(stage_sql, [_prepare_row(table_name, row) for row in batch])
            written += len(batch)
        if written:
            cursor.execute(
                sql.SQL("SELECT min({0}), max({0}) FROM {1}").format(
                    sql.Identifier(range_column), staging
                )
            )
            bounds = cursor.fetchone()
            min_date, max_date = bounds.values() if isinstance(bounds, Mapping) else bounds
            cursor.execute(delete_sql, (min_date, max_date))
            cursor.execute(
                sql.SQL("INSERT INTO {} ({}) SELECT {} FROM {}").format(
                    sql.Identifier(table_name), column_list, column_list, staging
                )
            )
        cursor.execute(sql.SQL("DROP TABLE {}").format(staging))
    return written


def replace_historical_daily(
    connection: psycopg.Connection,
    rows: Iterable[Mapping[str, Any] | Any],
    batch_size: int = 1000,
    *,
    start_date: date | None = None,
    end_date: date | None = None,
) -> int:
    return _replace_historical_table(
        connection,
        "historical_daily",
        rows,
        batch_size=batch_size,
        start_date=start_date,
        end_date=end_date,
    )


def replace_historical_followup(
    connection: psycopg.Connection,
    rows: Iterable[Mapping[str, Any] | Any],
    batch_size: int = 1000,
    *,
    start_date: date | None = None,
    end_date: date | None = None,
) -> int:
    return _replace_historical_table(
        connection,
        "historical_followup",
        rows,
        batch_size=batch_size,
        start_date=start_date,
        end_date=end_date,
    )


def replace_historical_coverage(
    connection: psycopg.Connection,
    daily_rows: Iterable[Mapping[str, Any] | Any],
    followup_rows: Iterable[Mapping[str, Any] | Any],
    batch_size: int = 1000,
    *,
    daily_range: tuple[date, date] | None = None,
    followup_range: tuple[date, date] | None = None,
) -> tuple[int, int]:
    """Atomically replace daily (by coverage_date) and follow-up (by event_start_date)."""
    daily_start, daily_end = daily_range or (None, None)
    followup_start, followup_end = followup_range or (None, None)
    with connection.cursor() as cursor:
        cursor.execute("LOCK TABLE historical_daily, historical_followup IN EXCLUSIVE MODE")
    daily_written = replace_historical_daily(
        connection,
        daily_rows,
        batch_size=batch_size,
        start_date=daily_start,
        end_date=daily_end,
    )
    followup_written = replace_historical_followup(
        connection,
        followup_rows,
        batch_size=batch_size,
        start_date=followup_start,
        end_date=followup_end,
    )
    return daily_written, followup_written


def replace_historical_baseline(
    connection: psycopg.Connection,
    rows: Iterable[Mapping[str, Any] | Any],
    batch_size: int = 1000,
    *,
    start_date: date | None = None,
    end_date: date | None = None,
) -> int:
    return _replace_historical_table(
        connection,
        "historical_baseline",
        rows,
        batch_size=batch_size,
        start_date=start_date,
        end_date=end_date,
    )


def write_metadata(connection: psycopg.Connection, key: str, value: str) -> None:
    with connection.cursor() as cursor:
        cursor.execute(
            "INSERT INTO serving_metadata (key, value) VALUES (%s, %s) "
            "ON CONFLICT (key) DO UPDATE SET value = EXCLUDED.value, updated_at = now()",
            (key, value),
        )


def read_metadata(connection: psycopg.Connection, key: str) -> str | None:
    with connection.cursor() as cursor:
        cursor.execute("SELECT value FROM serving_metadata WHERE key = %s", (key,))
        row = cursor.fetchone()
    return None if row is None else row["value"]


def upsert_live_coverage(
    connection: psycopg.Connection,
    rows: Iterable[Mapping[str, Any] | Any],
    batch_size: int = 1000,
) -> int:
    # Each stream update replaces its window total, so replaying a batch is safe.
    return _upsert_rows(connection, "live_coverage", rows, batch_size)


def upsert_live_baseline(
    connection: psycopg.Connection,
    rows: Iterable[Mapping[str, Any] | Any],
    batch_size: int = 1000,
) -> int:
    # One row per state-window, whether or not the window had a disaster article.
    return _upsert_rows(connection, "live_baseline", rows, batch_size)


def upsert_coverage_scores(
    connection: psycopg.Connection,
    rows: Iterable[Mapping[str, Any] | Any],
    batch_size: int = 1000,
) -> int:
    return _upsert_rows(connection, "coverage_scores", rows, batch_size)


def _read_coverage(
    connection: psycopg.Connection,
    table_name: str,
    start_date: date,
    end_date: date,
    state: str | None,
    limit: int | None,
    county_fips: str | None,
    geography: str | None,
    equals: Mapping[str, Any] | None = None,
) -> list[dict[str, Any]]:
    if start_date > end_date:
        raise ValueError("start_date must be on or before end_date")
    if limit is not None and limit < 1:
        raise ValueError("limit must be positive")
    _validate_county(county_fips)
    geography = geography or ("county" if county_fips is not None else "state")
    if geography not in {"state", "county", "all"}:
        raise ValueError("geography must be state, county, or all")
    if geography == "state" and county_fips is not None:
        raise ValueError("county_fips cannot be combined with geography=state")

    filters: list[sql.Composable] = []
    params: list[Any] = [start_date, end_date]
    if state is not None:
        filters.append(sql.SQL(" AND state = %s"))
        params.append(state)
    for column, value in (equals or {}).items():
        if value is not None:
            filters.append(sql.SQL(" AND {} = %s").format(sql.Identifier(column)))
            params.append(value)
    if county_fips is not None:
        filters.append(sql.SQL(" AND county_fips = %s"))
        params.append(county_fips)
    elif geography != "all":
        filters.append(
            sql.SQL(" AND county_fips IS NULL")
            if geography == "state"
            else sql.SQL(" AND county_fips IS NOT NULL")
        )

    limit_clause = sql.SQL("")
    if limit is not None:
        limit_clause = sql.SQL(" LIMIT %s")
        params.append(limit + 1)

    key_columns = TABLE_SPECS[table_name][1]
    statement = sql.SQL(
        "SELECT * FROM {} WHERE coverage_date BETWEEN %s AND %s{} ORDER BY coverage_date DESC, {}{}"
    ).format(
        sql.Identifier(table_name),
        sql.SQL("").join(filters),
        sql.SQL(", ").join(
            sql.Identifier(column) for column in key_columns if column != "coverage_date"
        ),
        limit_clause,
    )
    with connection.cursor() as cursor:
        cursor.execute(statement, params)
        rows = cursor.fetchall()
    if limit is not None and len(rows) > limit:
        raise ValueError(f"Query exceeded limit of {limit} rows")
    return rows


def read_historical_daily(
    connection: psycopg.Connection,
    start_date: date,
    end_date: date,
    state: str | None = None,
    limit: int | None = None,
    *,
    county_fips: str | None = None,
    geography: str | None = None,
) -> list[dict[str, Any]]:
    return _read_coverage(
        connection,
        "historical_daily",
        start_date,
        end_date,
        state,
        limit,
        county_fips,
        geography,
    )


def read_historical_followup(
    connection: psycopg.Connection,
    start_date: date,
    end_date: date,
    state: str | None = None,
    limit: int | None = None,
    *,
    county_fips: str | None = None,
    geography: str | None = None,
    event_start_date: date | None = None,
    disaster_type: str | None = None,
) -> list[dict[str, Any]]:
    """Follow-up rows by coverage_date; add event_start_date (and disaster_type) for one event.

    One event's whole window is ``start_date=event_start_date`` through
    ``event_start_date + timedelta(days=FOLLOWUP_DAYS)``.
    """
    return _read_coverage(
        connection,
        "historical_followup",
        start_date,
        end_date,
        state,
        limit,
        county_fips,
        geography,
        {"event_start_date": event_start_date, "disaster_type": disaster_type},
    )


def read_historical_baseline(
    connection: psycopg.Connection,
    start_date: date,
    end_date: date,
    state: str | None = None,
    limit: int | None = None,
    *,
    county_fips: str | None = None,
    geography: str | None = None,
) -> list[dict[str, Any]]:
    return _read_coverage(
        connection,
        "historical_baseline",
        start_date,
        end_date,
        state,
        limit,
        county_fips,
        geography,
    )


def read_live_coverage(
    connection: psycopg.Connection,
    start_date: date,
    end_date: date,
    state: str | None = None,
    limit: int | None = None,
    *,
    county_fips: str | None = None,
    geography: str | None = None,
) -> list[dict[str, Any]]:
    return _read_coverage(
        connection,
        "live_coverage",
        start_date,
        end_date,
        state,
        limit,
        county_fips,
        geography,
    )


def read_coverage_scores(
    connection: psycopg.Connection,
    start_date: date,
    end_date: date,
    state: str | None = None,
    limit: int | None = None,
    *,
    county_fips: str | None = None,
    geography: str | None = None,
) -> list[dict[str, Any]]:
    return _read_coverage(
        connection,
        "coverage_scores",
        start_date,
        end_date,
        state,
        limit,
        county_fips,
        geography,
    )


def read_historical_bounds(connection: psycopg.Connection) -> tuple[date, date] | None:
    """First and last coverage_date in historical_daily, or None when it is empty."""
    with connection.cursor() as cursor:
        cursor.execute(
            "SELECT min(coverage_date) AS first, max(coverage_date) AS last FROM historical_daily"
        )
        row = cursor.fetchone()
    if row is None or row["first"] is None:
        return None
    return row["first"], row["last"]


def _date_bounds(df, column: str = "coverage_date") -> tuple[date, date] | None:
    from pyspark.sql import functions as F

    bounds = df.agg(F.min(column), F.max(column)).first()
    if bounds is None or bounds[0] is None or bounds[1] is None:
        return None
    return bounds[0], bounds[1]


def load_historical_parquet(
    spark,
    daily_path: str,
    followup_path: str,
    *,
    dsn: str | None = None,
    batch_size: int = 1000,
    start_date: date | None = None,
    end_date: date | None = None,
    skip_outside_range: bool = False,
    baseline_path: str | None = None,
) -> tuple[int, int]:
    """Stream daily and follow-up Parquet outputs into Postgres in one transaction.

    With explicit bounds, a row outside them raises unless ``skip_outside_range`` is set, which
    reloads only that part of a larger output (daily by coverage_date, follow-up by onset).

    A complete baseline/ output replaces historical_baseline over the daily range. When no
    explicit path is given, look beside daily/. Only an absent inferred directory is treated
    as a legacy run. An explicit missing path or an interrupted output fails before any writes.
    """
    if batch_size < 1:
        raise ValueError("batch_size must be positive")
    if (start_date is None) != (end_date is None):
        raise ValueError("start_date and end_date must be provided together")
    if start_date is not None and start_date > end_date:
        raise ValueError("start_date must be on or before end_date")
    if skip_outside_range and start_date is None:
        raise ValueError("skip_outside_range needs start_date and end_date")

    def complete(path: str) -> bool:
        marker = spark._jvm.org.apache.hadoop.fs.Path(f"{path.rstrip('/')}/_SUCCESS")
        return marker.getFileSystem(spark._jsc.hadoopConfiguration()).exists(marker)

    def exists(path: str) -> bool:
        location = spark._jvm.org.apache.hadoop.fs.Path(path)
        return location.getFileSystem(spark._jsc.hadoopConfiguration()).exists(location)

    for path in (daily_path, followup_path):
        if not complete(path):
            raise ValueError(f"Incomplete Parquet output (missing _SUCCESS): {path}")
    baseline_candidate = baseline_path
    if baseline_candidate is None:
        parent = daily_path.rstrip("/").rpartition("/")[0]
        candidate = f"{parent}/baseline" if parent else "baseline"
        if exists(candidate):
            baseline_candidate = candidate
    if baseline_candidate is not None and not complete(baseline_candidate):
        raise ValueError(f"Incomplete Parquet output (missing _SUCCESS): {baseline_candidate}")
    baseline_df = spark.read.parquet(baseline_candidate) if baseline_candidate is not None else None

    daily_df = spark.read.parquet(daily_path)
    followup_df = spark.read.parquet(followup_path)
    unknown_daily = sorted(set(daily_df.columns) - set(HISTORICAL_DAILY_COLUMNS))
    unknown_followup = sorted(set(followup_df.columns) - set(HISTORICAL_FOLLOWUP_COLUMNS))
    if unknown_daily:
        raise ValueError(f"Unknown historical_daily columns: {', '.join(unknown_daily)}")
    if unknown_followup:
        raise ValueError(f"Unknown historical_followup columns: {', '.join(unknown_followup)}")

    if start_date is not None and end_date is not None:
        explicit_range = (start_date, end_date)
        daily_range = explicit_range
        followup_range = explicit_range
        if skip_outside_range:
            from pyspark.sql import functions as F

            daily_df = daily_df.where(F.col("coverage_date").between(start_date, end_date))
            followup_df = followup_df.where(F.col("event_start_date").between(start_date, end_date))
            if baseline_df is not None:
                in_range = F.col("coverage_date").between(start_date, end_date)
                baseline_df = baseline_df.where(in_range)
        daily_iter = daily_df.toLocalIterator()
        followup_iter = followup_df.toLocalIterator()
    else:
        daily_range = _date_bounds(daily_df, "coverage_date")
        raw_followup_range = _date_bounds(followup_df, "event_start_date")
        followup_range = raw_followup_range or daily_range
        daily_iter = daily_df.toLocalIterator() if daily_range else ()
        followup_iter = followup_df.toLocalIterator() if raw_followup_range else ()

    with connect_postgres(dsn) as connection:
        written = replace_historical_coverage(
            connection,
            daily_iter,
            followup_iter,
            batch_size=batch_size,
            daily_range=daily_range,
            followup_range=followup_range,
        )
        if daily_range is not None:
            replace_historical_baseline(
                connection,
                baseline_df.toLocalIterator() if baseline_df is not None else (),
                batch_size=batch_size,
                start_date=daily_range[0],
                end_date=daily_range[1],
            )
        run = daily_path.rstrip("/").removesuffix("/daily")
        write_metadata(connection, "historical_source", f"batch run {run}")
        return written


def main() -> None:
    parser = ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    init_parser = commands.add_parser(
        "init", help="Create the serving tables without deleting data"
    )
    init_parser.add_argument(
        "--schema", dest="schema_path", type=Path, help="Path to postgres_schema.sql"
    )
    load_parser = commands.add_parser(
        "load-historical",
        help="Replace historical daily and follow-up Parquet datasets in one transaction",
    )
    load_parser.add_argument(
        "--input",
        dest="input_path",
        help="Curated directory containing daily/ and followup/ Parquet subdirectories",
    )
    load_parser.add_argument("--daily", dest="daily_path", help="Path to daily Parquet directory")
    load_parser.add_argument(
        "--followup", dest="followup_path", help="Path to followup Parquet directory"
    )
    load_parser.add_argument(
        "--baseline", dest="baseline_path", help="Path to baseline Parquet directory (optional)"
    )
    load_parser.add_argument("--start", dest="start_date", type=date.fromisoformat)
    load_parser.add_argument("--end", dest="end_date", type=date.fromisoformat)
    load_parser.add_argument(
        "--require-range",
        action="store_true",
        help="Require --start and --end for complete batch replacements, including empty dates",
    )
    load_parser.add_argument(
        "--skip-outside-range",
        action="store_true",
        help="With --start/--end, load only rows in that range instead of failing on others",
    )
    load_parser.add_argument("--batch-size", dest="batch_size", type=int, default=1000)
    args = parser.parse_args()

    if args.command == "init":
        with connect_postgres() as connection:
            initialize_postgres(connection, args.schema_path)
        print("Postgres serving tables are ready.")
        return

    if args.batch_size < 1:
        parser.error("--batch-size must be positive")
    if args.require_range and (args.start_date is None or args.end_date is None):
        parser.error("--require-range requires both --start and --end")
    if (args.start_date is None) != (args.end_date is None):
        parser.error("Provide both --start and --end, or omit both")
    if args.start_date is not None and args.start_date > args.end_date:
        parser.error("--start must be on or before --end")
    if args.skip_outside_range and args.start_date is None:
        parser.error("--skip-outside-range requires --start and --end")

    daily_path = args.daily_path or (
        f"{args.input_path.rstrip('/')}/daily" if args.input_path else None
    )
    followup_path = args.followup_path or (
        f"{args.input_path.rstrip('/')}/followup" if args.input_path else None
    )
    if not daily_path or not followup_path:
        parser.error("Provide --input (with daily/ and followup/) or both --daily and --followup")

    import sys

    from pyspark.sql import SparkSession

    os.environ.setdefault("PYSPARK_PYTHON", sys.executable)
    os.environ.setdefault("PYSPARK_DRIVER_PYTHON", sys.executable)
    spark = (
        SparkSession.builder.appName("Load historical coverage into Postgres")
        .config("spark.sql.session.timeZone", "UTC")
        .getOrCreate()
    )
    try:
        daily_written, followup_written = load_historical_parquet(
            spark,
            daily_path,
            followup_path,
            batch_size=args.batch_size,
            start_date=args.start_date,
            end_date=args.end_date,
            # Only passed when set, so default calls keep their existing signature.
            **({"skip_outside_range": True} if args.skip_outside_range else {}),
            baseline_path=args.baseline_path,
        )
        print(
            f"Replaced {daily_written} historical daily rows and "
            f"{followup_written} historical follow-up rows."
        )
    finally:
        spark.stop()


if __name__ == "__main__":
    main()

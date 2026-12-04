# Postgres serving contract

`sql/postgres_schema.sql` creates three tables for the batch job, live stream, and dashboard. New Compose volumes initialize from this file. `make postgres-init` creates missing tables and applies the scripts in `sql/migrations/` to the database configured by `POSTGRES_URL`. The county migration preserves existing state rows and is safe to repeat. The Compose init mount does not rerun against existing volumes, so run `make postgres-init` after updating this code.

These files contain ordinary PostgreSQL SQL. Compose or `initializePostgres()` executes
that SQL on the database server; saving the files alone does not create any database
objects. The Python functions use the `psycopg` driver, not an ORM.

- `historical_coverage`: one row per state, county (if present), coverage day, disaster type, and optional event start day. `coverage_lag_days` is the difference between the coverage day and event start day. A null start day represents a daily aggregate, rather than a follow-up grouped by start day. `article_count` stays null until all 96 GKG quarter-hour files arrived; `observed_article_count` may be zero after at least one file arrived. `baseline_article_count` stores complete baseline volume; `observed_baseline_article_count` can retain a partial baseline count.
- `live_coverage`: one row per state, county (if present), day, disaster type, and window. Repeated writes replace cumulative counts for that window, making stream replay safe.
- `coverage_scores`: predictions keyed by state, county (if present), day, type, source, and model version. The dashboard can compare `observed_article_count` with `predicted_article_count`; the team can still choose its undercoverage formula.

Use `connectPostgres()` and the `upsert*` / `read*` functions in `news_and_bias.serving.postgres`. Pass dictionaries or Spark Row values. The caller owns the transaction and should use `with connectPostgres() as connection:` to commit on success. The historical writer accepts the original batch column `noaa_flood_records` as `noaa_event_count` and defaults its type to `Flood`.

The Batch v2 field adapters match `origin/feat_batch_v2` at `a8936c7`:

| Batch field | Stored field |
|---|---|
| `hazard` | `disaster_type` (`flood` uses the original `Flood` value) |
| `lag_days` | `coverage_lag_days` |
| `total_article_count` | `baseline_article_count` |
| `observed_total_article_count` | `observed_baseline_article_count` |
| `county_fips` | `county_fips`, unchanged |
| `cz_name`, when `cz_type == "C"` and FIPS is present | `county_name` |

Conflicting aliases are rejected. Existing daily and follow-up outputs can be loaded
separately; the optional event start day keeps their keys distinct. Follow-up rows are
grouped by event start day, not by individual NOAA event ID.

## County geography

`county_fips` is the full five-digit string, such as `01001`, retaining its leading zero.
`county_name` is optional descriptive metadata and is never the join key. A null FIPS
identifies a state aggregate. A row with a county name but no FIPS is rejected to prevent
accidentally treating a county count as a state total. NOAA forecast-zone (`Z`) and marine
(`M`) codes must not be supplied as county FIPS.

All three uniqueness rules include the county FIPS. PostgreSQL's `NULLS NOT DISTINCT`
keeps repeated state-level writes idempotent while allowing multiple counties in the
same state. The migration replaces only the old state-only uniqueness constraints.

The teammate's Batch v2 currently retains county fields in `clean/noaa_events` but still
aggregates and joins on state/day/hazard. These helpers support county-level curated
rows once Bundle 2 emits them; they do not infer a county from state totals or perform
GDELT-to-NOAA matching. County counts and their baselines must use the same geography.

## Batch handoff

```bash
make postgres-init
make load-historical ARGS="--input data/curated/flood_coverage/2025-07-05_2025-07-06 --batch-size 1000"
```

The loader reads Parquet through Spark and sends one partition at a time to a batched
writer. The whole load is one transaction: a failed row rolls back that load.
An updated key replaces its prior values, including nulls. `Upserted N` reports input rows
processed, including updates; it is not the total number of records in the table.

## Dashboard and stream calls

```python
from datetime import date
from news_and_bias.serving.postgres import connectPostgres, readHistoricalCoverage

with connectPostgres() as connection:
    rows = readHistoricalCoverage(connection, date(2025, 7, 5), date(2025, 7, 6), state="TX")
    countyRows = readHistoricalCoverage(
        connection, date(2025, 7, 5), date(2025, 7, 6), countyFips="48201"
    )
```

`readLiveCoverage()` and `readCoverageScores()` accept the same date, state, county,
geography, and limit arguments. Calls without a county filter return state rows by
default, so existing dashboards do not mix state totals with county counts. Use
`geography="county"` for county rows or `geography="all"` to inspect both explicitly.
These helpers return stored rows and do not sum counties into state totals. Date bounds
are inclusive. The default limit is 1,000 rows. Results are
dictionaries; money and predictions use `Decimal`, dates use `date`, and timestamps use
timezone-aware `datetime` values.

For `foreachBatch`, call `upsertLiveCoverage(connection, batch.toLocalIterator())` inside
the connection context. Each row must include the state, day, disaster type, both window
timestamps, and its cumulative `observed_article_count`. Replaying the same window
replaces its total instead of adding it again. A score also needs `source` (`historical`
or `live`), `model_version`, and `predicted_article_count`.

## Verification

```bash
POSTGRES_TEST_DSN=postgresql://gdelt:gdelt@localhost:5432/gdelt uv run pytest tests/test_postgres.py -q
```

Tests run in separate transaction-scoped schemas and leave existing tables alone.
They cover schema setup, null versus zero, repeated upserts, event-day lag, live counts,
scores, county isolation and filters, Batch v2 aliases, legacy migration, invalid rows,
and rollback across writer batches. An end-to-end Parquet smoke
run uses synthetic data; it does not establish results on the full GDELT/NOAA history.

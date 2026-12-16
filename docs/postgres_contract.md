# Postgres serving contract

`sql/postgres_schema.sql` creates four coverage tables for the batch job, live stream, and dashboard, plus a Census `population_estimates` table (see below). New Compose volumes initialize from this file. `make postgres-init` creates missing tables in the database configured by `POSTGRES_URL`. The Compose init mount does not rerun against existing volumes, so run `make postgres-init` after updating the schema.

These files contain ordinary PostgreSQL SQL. Compose or `initialize_postgres()` executes that SQL on the database server; saving the files alone does not create any database objects. The Python functions use the `psycopg` driver, not an ORM.

## Tables

- `historical_daily`: one row per state, optional `county_fips`, `coverage_date`, and `disaster_type`. Includes `within_noaa_window` and `noaa_event_types` (`TEXT[]`). `article_count` stays null until all 96 GKG quarter-hour files arrived; `observed_article_count` may be zero after at least one file arrived. `baseline_article_count` stores complete baseline volume; `observed_baseline_article_count` can retain a partial baseline count.
- `historical_baseline`: one row per state (or `county_fips`) and `coverage_date` with every GDELT article located there, about anything (`baseline_article_count` when all 96 files arrived, `observed_baseline_article_count` always). `historical_daily` only has a row when a hazard is active, so shares of a state's news divide by this table. Read it with `read_historical_baseline`.
- `serving_metadata`: key/value notes about the loaded data. `historical_source` is `synthetic` after `seed-dashboard`, or `batch run <path>` after `load-historical`.
- `historical_followup`: one row per state, optional `county_fips`, `coverage_date`, `disaster_type`, and `event_start_date`, with required `coverage_lag_days` (`coverage_date - event_start_date >= 0`). Separating daily and follow-up tables prevents double-counting when summing across rows.
- `live_coverage`: one row per state, optional `county_fips`, `coverage_date`, `disaster_type`, `window_start`, and `window_end`. Enforces `coverage_date = (window_start AT TIME ZONE 'UTC')::date`. Repeated writes replace cumulative counts for that window, making stream replay safe.
- `live_baseline`: one row per state, `window_start`, and `window_end` with every live article located in that state (`baseline_article_count`), including windows with no disaster article and so no `live_coverage` row. `make score-live` sums a state's daily news volume from here. Same date check as `live_coverage`.
- `coverage_scores`: predictions keyed by state, optional `county_fips`, `coverage_date`, `disaster_type`, `source`, and `model_version`.

All coverage count tables (`historical_daily`, `historical_followup`, `live_coverage`) also include a nullable `high_confidence_article_count` column (`>= 0`): the articles in `observed_article_count` that carry at least one tag for that hazard scoring 0.6 or more in `tag_confidence.py` (see below). Batch v2 fills it for both historical tables; `live_coverage` may leave it null until the stream does the same.

## Tag confidence

GDELT assigns `NATURAL_DISASTER_*` tags by keyword, so some tags are mostly about something else: `ICE` is usually immigration news. `src/news_and_bias/tag_confidence.py` scores each tag by its `on_topic` share from the tag audit (`docs/gdelt_tag_audit.md`, `make audit-tags`). An article counts as high-confidence for a hazard when at least one of its tags that maps to that hazard scores `HIGH_CONFIDENCE` (0.6) or more. Tags the audit saw fewer than 10 times are unscored and never count.

`high_confidence_article_count` follows `observed_article_count`: it is zero once at least one GKG file arrived and is never larger than `observed_article_count`. For complete-day comparisons, use it only where `gkg_day_complete` is true, as with `article_count`. Report both numbers: all-tags coverage (`observed_article_count` / `article_count`) and high-confidence coverage.

## Population and per-capita views

`population_estimates` holds US Census population estimates: one row per `state`, optional `county_fips` (state rows have it null), and `year`, with `population`, `vintage` and `source`. Load it with `make population` (`python -m news_and_bias.population download`, then `load`); a load replaces the whole table in one transaction.

`historical_daily_per_capita` and `historical_followup_per_capita` return every row of their base table plus `population`, `population_year`, `articles_per_100k` and `observed_articles_per_100k`. Each row gets the estimate for its own geography and the year of its `coverage_date`, clamped to the loaded years. `articles_per_100k` is null wherever `article_count` is (incomplete archive days) and where no estimate matches: Connecticut's county rows, since the Census publishes planning regions (`09110`–`09190`) instead of counties. As with the base tables, compare state rows with state rows and county rows with county rows.

## Explicit column contract

Loaders do **not** rename columns or silently drop unknown ones. Callers (including Batch v2's final `select`) must supply the stored column names below; unknown columns or missing required fields raise `ValueError`. The one exception is the four columns marked "default" below (`within_noaa_window`, `noaa_event_count`, `noaa_event_types`, `gkg_day_complete`): when they are absent or `None`, the loader fills in their SQL default (`FALSE`, `0`, `'{}'`, `FALSE`) rather than failing.

| Column | Type | `historical_daily` | `historical_followup` | `live_coverage` | `coverage_scores` |
|---|---|---|---|---|---|
| `state` | `TEXT` (`^[A-Z]{2}$`) | required | required | required | required |
| `county_fips` | `TEXT` (`^[0-9]{5}$`) | nullable | nullable | nullable | nullable |
| `county_name` | `TEXT` (requires `county_fips`) | nullable | nullable | nullable | nullable |
| `coverage_date` | `DATE` | required | required | required | required |
| `disaster_type` | `TEXT` (lowercase `hazards.py` key) | required | required | required | required |
| `event_start_date` | `DATE` | — | required | — | — |
| `coverage_lag_days` | `INTEGER` | — | required | — | — |
| `within_noaa_window` | `BOOLEAN` (default `FALSE`) | optional | — | — | — |
| `noaa_event_count` | `BIGINT` (default `0`) | optional | optional | — | — |
| `noaa_event_types` | `TEXT[]` (default `'{}'`) | optional | optional | — | — |
| `property_damage_usd` | `NUMERIC(18, 2)` | nullable | nullable | — | — |
| `crop_damage_usd` | `NUMERIC(18, 2)` | nullable | nullable | — | — |
| `deaths` | `BIGINT` | nullable | nullable | — | — |
| `injuries` | `BIGINT` | nullable | nullable | — | — |
| `observed_article_count` | `BIGINT` | nullable | nullable | required | nullable |
| `article_count` | `BIGINT` | nullable | nullable | — | — |
| `observed_source_count` | `BIGINT` | nullable | nullable | nullable | — |
| `baseline_article_count` | `BIGINT` | nullable | nullable | nullable | nullable |
| `observed_baseline_article_count` | `BIGINT` | nullable | nullable | — | — |
| `high_confidence_article_count` | `BIGINT` | nullable | nullable | nullable | — |
| `gkg_files_received` | `INTEGER` (0..96) | nullable | nullable | — | — |
| `gkg_day_complete` | `BOOLEAN` (default `FALSE`) | optional | optional | — | — |
| `window_start` | `TIMESTAMPTZ` | — | — | required | — |
| `window_end` | `TIMESTAMPTZ` | — | — | required | — |
| `source` | `TEXT` (`historical` \| `live`) | — | — | — | required |
| `model_version` | `TEXT` | — | — | — | required |
| `predicted_article_count` | `NUMERIC(18, 4)` | — | — | — | required |

`disaster_type` preserves the exact lowercase hazard key from `hazards.py` (for example `"flood"`, `"tornado"`, `"heat"`, `"unmapped_gdelt"`). Every table has a `<table>_disaster_type_lowercase` CHECK, and the Python writers raise `ValueError` first, so `"Flood"` is rejected rather than stored beside `"flood"`. Rerun `make postgres-init` to add the CHECK to an existing database. Present-but-`None` values for defaulted columns (`within_noaa_window`, `noaa_event_count`, `noaa_event_types`, `gkg_day_complete`) are coerced to their SQL defaults instead of failing with `NOT NULL` errors.

## County geography

`county_fips` is the full five-digit string, such as `01001`, retaining its leading zero. `county_name` is optional descriptive metadata and is never the join key. A null FIPS identifies a state aggregate. A row with a county name but no FIPS is rejected to prevent accidentally treating a county count as a state total. NOAA forecast-zone (`Z`) and marine (`M`) codes must not be supplied as county FIPS.

All four uniqueness constraints include `county_fips` with `NULLS NOT DISTINCT`, keeping repeated state-level writes idempotent while isolating county rows in the same state.

For direct SQL analysis, use `historical_daily_state`, `historical_daily_county`,
`historical_followup_state`, and `historical_followup_county`. Each view filters its geographic
level and adds `geography_level` (`state` or `county`). The base tables still contain overlapping
state and county totals; do not sum them together. Rerun `make postgres-init` to add these views
to an existing database.

## Batch handoff

Use `make load-batch` for full batch reruns: it passes `--require-range` to the shared loader,
which requires both `--start` and `--end` before starting Spark. This clears stale rows on dates
that no longer appear in the output, including empty boundary days. Direct `load-historical`
calls still support inferred ranges for ad-hoc loads; inference cannot clear dates absent from
the new data.

```bash
make postgres-init
make load-historical ARGS="--input <printed-run-directory> --start 2025-07-05 --end 2025-07-06 --batch-size 1000"
```

`load-historical` streams both `<input>/daily` and `<input>/followup` via `toLocalIterator()` in batches inside **one single transaction** (with `--start`/`--end` optional, defaulting to inferred bounds). For `historical_daily`, `replace_historical_daily` deletes existing rows within the `coverage_date` range before inserting replacements; for `historical_followup`, `replace_historical_followup` deletes by `event_start_date` instead of `coverage_date` so follow-up windows from earlier event cohorts remain intact. If either table fails, the whole transaction rolls back. Without `--start`/`--end`, the Python `replace_historical_*` helpers stream rows into a temporary staging table, read the date range from it, then replace that range, so a full-year load never has to fit in Python memory.

With `--start`/`--end`, a row outside the range is an error by default. Add `--skip-outside-range` to reload only part of a larger output folder: daily rows are kept by `coverage_date` and follow-up rows by `event_start_date` within the range, and other dates in Postgres are untouched.

## Dashboard and stream calls

```python
from datetime import date
from news_and_bias.serving.postgres import connect_postgres, read_historical_daily

with connect_postgres() as connection:
    rows = read_historical_daily(connection, date(2025, 7, 5), date(2025, 7, 6), state="TX")
    county_rows = read_historical_daily(
        connection, date(2025, 7, 5), date(2025, 7, 6), county_fips="48201"
    )
```

To pull one event's whole 15-day window, pass `event_start_date` (and usually `disaster_type`) to `read_historical_followup()`:

```python
from datetime import timedelta

onset = date(2025, 7, 5)
window = read_historical_followup(
    connection,
    onset,
    onset + timedelta(days=14),
    state="TX",
    event_start_date=onset,
    disaster_type="flood",
)
```

`read_historical_daily()`, `read_historical_followup()`, `read_live_coverage()`, and `read_coverage_scores()` accept `start_date`, `end_date`, `state`, `limit`, `county_fips`, and `geography`. Calls without a county filter return state rows by default so dashboards do not mix state totals with county counts. Use `geography="county"` for county rows or `geography="all"` to inspect both. Date bounds are inclusive. `limit` defaults to `None` (no truncation); if an explicit `limit` is supplied and more matching rows exist, the reader raises `ValueError` instead of silently truncating.

For `foreachBatch`, call `upsert_live_coverage(connection, batch.toLocalIterator())` inside the `with connect_postgres() as connection:` context. Each row must include `state`, `coverage_date` (matching `window_start` UTC date), `disaster_type`, `window_start`, `window_end`, and cumulative `observed_article_count`.

## Verification

Run the full suite with an isolated temporary Compose database:

```bash
make test-serving
```

Or against an already running Postgres 16 database:

```bash
POSTGRES_TEST_DSN=postgresql://gdelt:gdelt@localhost:5432/gdelt uv run pytest tests/test_postgres.py -q
```

# news-and-bias

How does news coverage of US natural disasters relate to what actually happened?
This project combines **GDELT 2.0** (global news, updated every 15 minutes) with the
**NOAA Storm Events** database (official US storm records) in a Lambda architecture.

![Architecture](docs/architecture.png)

| Layer | Flow | Code |
|---|---|---|
| Speed | GDELT 15-min files → Poller → Kafka → Spark Structured Streaming → streaming storage | `ingest/`, `stream/` |
| Batch | Historical GDELT + NOAA → raw storage → clean → join → train → model | `batch/` |
| Serving | Live + historical aggregates → Postgres → dashboard | `serving/`, `dashboard/` |

## Repo layout

```
src/news_and_bias/  pipeline code (to be written; see docs/STRUCTURE.md)
notebooks/          data exploration (start here)
docs/               architecture diagram + planned code structure
data/               local data, never committed
```

**[docs/STRUCTURE.md](docs/STRUCTURE.md)** lays out the planned files (poller, streaming handler,
batch jobs, serving, dashboard, SQL, tests): what each one does, which `make` command runs it,
and the data quirks to handle.

## Setup

Requirements:
- Python 3.12 and [uv](https://docs.astral.sh/uv/) (`brew install uv`)
- **Java 17** for Spark. Spark does not support newer Java versions such as 25. With SDKMAN: `sdk install java 17.0.13-tem`, then `sdk use java 17.0.13-tem` in this folder.
- Docker, for Kafka and Postgres

```bash
cp .env.example .env      # then fill in values
uv sync                   # creates .venv and installs everything
make up                   # start Kafka + Postgres
make test
```

Run `make help` to see every command.

## July scale study and presentation charts

Bundle 6's [executed findings notebook](notebooks/scale_findings.ipynb) covers July 2025
onsets with GDELT follow-up requested through August 14. It includes archive-completeness
checks, state coverage shares, follow-up curves, and measured local input-size runs.
The small aggregate snapshots and chart exports are included, so the notebook can be read
or rerun without the raw archives. See [the reproduction guide](docs/scale_findings.md)
for the Spark commands, analysis rules, and limitations. These are descriptive all-tag
findings; the study does not claim proven bias, a full-year run, or cluster speedup.

## Historical disaster coverage sample

With Python and Spark set up, run these commands from the repository root. This selects July 5
for NOAA event starts and downloads GDELT archives from July 5 through July 19, plus NOAA's annual
Storm Events Details file. The 15 days of zipped GDELT input were about 7 GiB in the example run.

```bash
make backfill ARGS="--start 2025-07-05 --end 2025-07-05"
make clean-data
make join ARGS="--start 2025-07-05 --end 2025-07-05"
```

`DATA_ROOT` defaults to `./data`. The clean tables keep original GDELT disaster tags and NOAA event
types for the 50 states and D.C. `clean/gdelt_baseline` counts distinct article URLs per state and
UTC day from all GDELT web articles with a U.S. state mention. `clean/noaa_quality` records rejected
events and flags malformed damage amounts, which stay null in accepted events.

`clean/noaa_events` retains `state_fips` (two digits), `cz_fips` (three digits), `cz_name`,
and `cz_type` (C = county/parish, Z = forecast zone, M = marine). `county_fips` is the five-digit
state-plus-county identifier only for C records with valid codes; it stays null for zones and
marine areas. Missing or malformed geography is flagged in `quality_issues` without dropping
an otherwise valid event. The original CSV archives are retained unchanged.

GDELT clean disaster rows also retain `county_fips_codes`, a deduplicated list per article-state.
Only US city/landmark ADM2 codes agreeing with the reported state are converted (e.g. `AL003`
becomes `01003`). State-only mentions and invalid/mismatched county codes have no county match;
their articles still contribute to the state totals. City names are not used as county names.
`clean/gdelt_county_baseline` counts all distinct URLs mentioning each county per UTC day.
Rerun `make clean-data` when upgrading old clean files to this schema.

The join writes two Parquet tables into a new immutable run directory under
`curated/disaster_coverage/2025-07-05_2025-07-05/run-<id>/` and prints its exact path.
Each table combines state and county rows before a single write. An interrupted run cannot
overwrite a previous run; the loader requires both tables' Spark `_SUCCESS` markers.

- `daily` has a row per state, optional county, UTC date, and `disaster_type` when either a NOAA event begins or GDELT
  records disaster coverage. `within_noaa_window` indicates whether a NOAA event of the same
  hazard began in the same geography on that date or in the previous 14 days.
- `followup` has 15 points per state, optional county, NOAA onset date, and disaster type.
  `coverage_lag_days` runs from 0 to 14.
  The same article can appear in overlapping onset groups, so counts across those groups cannot
  be added to measure unique coverage. NOAA impact totals describe the onset group and repeat
  across its lag rows.
- Compute coverage share as `article_count / baseline_article_count` when the baseline is positive;
  otherwise it is null. It is not a stored column in the serving contract. A URL can count in
  multiple hazards. Geography and hazard matches indicate candidate coverage, not a verified
  article-to-event link.
  The crosswalk in `hazards.py` groups tag variants and keeps unmatched NOAA and GDELT categories
  separate. Original labels remain in the clean tables.
- `article_count` and `baseline_article_count` require all 96 GDELT archive slots. A partial day's
  counts are available as `observed_article_count` and `observed_baseline_article_count`.
  Missing days remain null. `high_confidence_article_count` stays null for Bundle 8 to populate.

### County matching and state fallback

Both tables contain **two separate geographic views**. A non-null `county_fips` means an exact
county-code join, using only NOAA C records and articles mentioning that county. Null `county_fips`
means the all-article/all-event state aggregate, the fallback for missing county information and
NOAA forecast zones within the supported states. Marine records remain in clean data but are
excluded from land-based state and county aggregates. County names come from NOAA when
available; the numeric code remains the key. County rows without a NOAA match are retained too.

Never add county rows to state totals: they overlap. Choose one geographic view. A state-only
article is not copied into every county, and a zero county count means no matching county-tagged
articles in the observed files, not proof that a disaster was unreported. Automated geocoding and
disaster tags can be wrong; the original tags are retained for the separate confidence-scoring work.

### Postgres handoff

Initialize the serving schema (including the geography views) and load
the **complete** selected date range, not a filtered subset:

```bash
make postgres-init
make load-batch ARGS="--input <printed-run-directory> --start 2025-07-05 --end 2025-07-05"
```

The Parquet files use the exact stored column names from Bundle 1, including lowercase
`disaster_type`, `coverage_lag_days`, `within_noaa_window`, and `noaa_event_types`.
`load-batch` calls the shared `serving.postgres load-historical` command with `--require-range`,
requiring both `--start` and `--end` before starting Spark. This ensures empty days at the edges
of a rerun still replace stale rows. Direct `load-historical` calls may omit both bounds for
ad-hoc loads, but then only the range present in the data is replaced. The shared loader streams
rows in batches and replaces both tables in one transaction. Daily rows are replaced by coverage
date; follow-ups by **event-start date**, preserving other onsets whose follow-up windows overlap.
When the run has a `baseline/` output (every article per state and day, about anything), it replaces
`historical_baseline` over the daily range; runs from before that output existed leave it empty, and
the dashboard uses the labelled legacy fallback. A present baseline directory without `_SUCCESS`,
or a missing path passed explicitly with `--baseline`, fails before any database changes. Only
an absent automatically discovered baseline directory is considered a legacy run. In confidence
mode, dates with news but no confidence scores are shown as **Unscored days**: available counts
remain visible, while the affected state's share and comparative gap are left blank.
Explicit date bounds also remove stale rows when the new result is empty. A failed second table
rolls back both writes. This loader only replaces historical tables, never live counts or scores.

For SQL analysis, use `historical_daily_state`, `historical_daily_county`,
`historical_followup_state`, or `historical_followup_county`. These views expose an explicit
`geography_level`; the underlying tables contain overlapping geographic totals and must not be
summed without a geography filter.

Run `POSTGRES_TEST_DSN=<isolated-test-dsn> uv run pytest tests/test_batch_load.py -q` to check
county round-trips, replay, rollback, incomplete outputs, empty reloads, and overlapping cohorts.
Unsupported NOAA states are recorded in `noaa_quality` with the original event ID and state.
The hazard crosswalk now includes CYCLONE, ERUPTION, TREMOR, and NOAA Volcanic Ashfall
(also accepting Volcanic Ash). Rerun
cleaning, joining, and loading to apply these corrections to existing data.

### Coverage model

`make train` fits a Poisson regression (log link, Spark ML) that predicts each state-day's
`article_count` from NOAA property and crop damage, deaths, injuries, event count, whether a NOAA
event of that hazard is in its 14-day window, the hazard, the state's Census population and the
day's baseline article volume. Only complete GKG days with a positive baseline are used, and
county rows are left out so overlapping state and county totals never train together. Coverage
well below the prediction is the "lack of coverage" signal.

**State is not a feature by default.** With a log link, a per-state intercept pulls each state's
total prediction to its observed total, so "which states are under-covered" could never show up
in the residuals. `log_population` (from `make population`, Bundle 9) controls for state size
instead. `--categorical state disaster_type` adds the state dummies back; `--categorical` with
no names also drops the hazard, to compare hazards with each other.

```bash
make population                                 # once, so the model can use state population
make train                                      # newest complete run per batch date range
make train ARGS="--input <run-dir> --input <run-dir>"
make train ARGS="--score-postgres"              # also write historical scores to coverage_scores
make train ARGS="--target high_confidence_article_count"   # Bundle 8 high-confidence counts
make train ARGS="--holdout-days 7 --no-population"
```

Each model goes to `DATA_ROOT/models/<UTC timestamp>/` with `metadata.json` (features,
coefficients, training range, and holdout RMSE and Poisson deviance next to a flat
share-of-baseline guess). The holdout is the last 7 coverage dates (`--holdout-days`), so no
day, and no day of the same disaster, is in both the training and test sets. The comparator's
rate is fitted on the training dates, and both the holdout and in-sample rates are saved in
metadata. Overlapping inputs replace whole date ranges, so removed hazard rows and empty dates
cannot revive older observations. Keep each run under its `YYYY-MM-DD_YYYY-MM-DD` parent when
copying it for `--input`; the loader rejects missing bounds or rows outside them. Later inputs
win overlaps. Retrain after the hazard mapping changes (as with `severe_storm` in #13): a model
puts hazards it never saw into an "unseen" bucket.

The metadata file is written last, so `load_latest_model()` skips interrupted runs. Model files
are read and written through Hadoop's FileSystem, so `DATA_ROOT` can be local, `hdfs://` or
`gs://`. Historical scores report the complete-day count as `observed_article_count`, which
stays null for incomplete days.

`make score-live` scores today's live coverage: it sums the stream's 15-minute `live_coverage`
windows to state-day rows per hazard (each window's baseline counted once), scores them with the
newest model and the `make population` Census file, and upserts `source='live'` rows into
`coverage_scores` for the dashboard's Model check. `ARGS="--every 900"` rescores every 15 minutes
while the stream runs; `--model` and `--population` override the defaults. `unmapped_gdelt` rows
are skipped because that tag has no NOAA hazard.

**Reading live scores.** Live rows have no NOAA record yet, so they are scored as having no
confirmed impact. The prediction is a full-day count, while a live row is a running window, so
early in the day observed coverage is naturally below it. The partial baseline lowers the
prediction somewhat, but an early "under-covered" live flag should not be read as a finding.

### Verified sample (December 6)

Reprocessed the 1,440 July 5-19, 2025 GKG archives and the NOAA 2025 details archive, then joined
July 5 onsets with days 0-14 of follow-up. The output contains 2,413 daily rows (604 state,
1,809 county) and 885 follow-up rows (315 state, 570 county). All 59 onset/geography/hazard
groups have 15 follow-up days. These are different views and repeated cohorts, not additive
counts of unique news articles or disasters.

Tested together with Bundle 1 commit `734ad7c` in an isolated worktree and local PostgreSQL 16:
39 tests passed. This sample predates the marine exclusions and crosswalk additions above.
Both real-data loads produced exactly 2,413 daily and 885 follow-up
database rows, with no duplicates after replay. The existing Texas flood state counts remained
3,882 disaster articles out of 6,027 total URLs on July 5. This verifies the 15-day sample, not
a full-year scale run; tag-confidence scoring and the scale study are separate bundles.

Field references are the [GDELT GKG codebook](https://data.gdeltproject.org/documentation/GDELT-Global_Knowledge_Graph_Codebook-V2.pdf)
and [NOAA bulk CSV guide](https://www.ncei.noaa.gov/pub/data/swdi/stormevents/csvfiles/Storm-Data-Bulk-csv-Format.pdf).

## Postgres serving store

After `make join`, load both `daily/` and `followup/` Parquet directories atomically into Postgres:

```bash
docker compose up -d --wait postgres
make postgres-init
make load-historical ARGS="--input <printed-run-directory> --start 2025-07-05 --end 2025-07-06"
```

Set `POSTGRES_URL` in `.env` for another database. Loading replaces `historical_daily` by `coverage_date` and `historical_followup` by `event_start_date` in one transaction (preserving overlapping earlier event cohorts; pass `--start`/`--end` for explicit range replacement including empty datasets). The writer preserves missing counts as null and streams rows in batches. Batch, streaming, and dashboard callers share the snake_case functions documented in [the serving contract](docs/postgres_contract.md). All four tables support optional five-digit county FIPS codes. Reads default to state rows and do not silently truncate; a county filter selects county rows.

To run database integration tests, use an isolated test database:

```bash
make test-serving
```

This starts a temporary copy of the Compose Postgres service on a free local port, runs the full test suite, and removes only that test database. To use a test database you already started:

```bash
POSTGRES_TEST_DSN=postgresql://gdelt:gdelt@localhost:5432/gdelt uv run pytest tests/test_postgres.py -q
```

Each database test creates its own schema and rolls back its changes. CI runs these tests
against Postgres 16; without `POSTGRES_TEST_DSN`, only the database tests are skipped.

## Dashboard

A Streamlit app (`dashboard/app.py`) that reads only from the serving tables. Each tab has a
collapsible filter bar, and every chart has hover details and zoom. The tabs are:

- **Coverage gap:** a US map of one disaster type by state, colored by coverage gap (articles per
  unit of harm against the typical disaster in the chosen dates), articles, or share of the state's
  news. Below it are every disaster ranked by coverage gap, a scatter of articles against harm, and
  the table behind them. The gap counts each onset's articles over days 0–14 from
  `historical_followup`, so an onset near the end of the dates isn't cut short; onsets whose window
  isn't fully loaded, has a day missing any GKG files, or (in confidence mode) is unscored are left out.
- **Disaster timeline:** articles on each day 0–14 after one NOAA onset, from `historical_followup`.
- **Live:** the newest 15-minute stream windows from `live_coverage`, and model scores once they exist.
- **Findings:** empty until the team writes up conclusions from the real data (the `FINDINGS` list in
  `dashboard/app.py`).
- **Glossary:** what each measure means and where it comes from.

The look (Source Serif 4 headlines, Libre Franklin text) is set in `.streamlit/config.toml`.

![Coverage gap tab, showing synthetic seed data](docs/dashboard_coverage_gap.png)

*The Coverage gap tab running on `make seed-dashboard` data. The numbers are made up.*

To try it before real data is loaded, fill a local Postgres with synthetic rows:

```bash
make up
make seed-dashboard              # ARGS="--with-scores" also adds fake model scores
make dashboard
```

The seed writes July 5–24, 2025 historical rows and the last six hours of live windows. The numbers
are made up, and the script refuses to run against a non-local database. A line under the title says
whether the loaded data is synthetic or a real batch run, which dates are loaded, and how many days
had all of GDELT's files.

Load real data into a **fresh** database. `make load-batch` only replaces the dates it loads, so over
seeded data it would leave the seed's other dates and its synthetic live windows and scores in place.
`make down` keeps the database volume; `docker compose down -v` deletes it:

```bash
docker compose down -v           # deletes the local database, including any seeded rows
make up
make load-batch ARGS="--input <run-directory> --start 2025-07-05 --end 2025-07-19"
make dashboard
```

For the July 5–19, 2025 sample, follow-up days after July 19 (out to August 2) have no news data
and show as gaps on the timeline. The pure data shaping
lives in `serving/dashboard_data.py` and is unit tested; `tests/test_dashboard_app.py` renders the
app with stubbed reads, so it needs no database.

### Population and per-capita coverage

Coverage can be compared per capita with US Census population estimates
([Population Estimates Program](https://www.census.gov/programs-surveys/popest.html),
county totals file `co-est2025-alldata.csv`, July 1 estimates for 2020–2025):

```bash
make population                 # download into DATA_ROOT/raw/census, then load Postgres
make population ARGS="--input /path/to/co-est2025-alldata.csv"  # existing file; no download
```

This fills `population_estimates` (one row per state or county FIPS and year). The views
`historical_daily_per_capita` and `historical_followup_per_capita` add `population`,
`population_year`, `articles_per_100k` (from the complete-day `article_count`) and
`observed_articles_per_100k` to every row, matching state rows to the state estimate and
county rows to the county estimate. On Parquet outputs, `add_population()` in
`src/news_and_bias/population.py` adds the same columns in Spark. Connecticut county rows
get no population, because the Census now publishes its planning regions instead of counties.

## Speed layer (Kafka + Spark streaming)

Run the Spark Structured Streaming handler after Kafka and Postgres are up:

```bash
make up
make postgres-init
make stream ARGS="--starting-offsets earliest"
```

On a cluster, omit `--master` / `SPARK_MASTER` and submit via `spark-submit` (for example `spark-submit --master yarn ...`) so `build_spark_session` uses the cluster master instead of overriding driver host or Python worker settings.

- **Checkpoint resets**: `SPARK_CHECKPOINT_DIR` (default `DATA_ROOT/checkpoints/gdelt_stream`) stores window state and `spark.sql.shuffle.partitions` (default `8`). Deleting or resetting the checkpoint mid-window restarts streaming counters at zero and `upsert_live_coverage` will overwrite Postgres with smaller partial counts unless replayed from earlier offsets.
- **Source counts vs. batch**: live windows compute `approx_count_distinct` over normalized `source_name` (falling back to URL hostname) because Structured Streaming restricts exact `count_distinct` in stateful streaming aggregations, whereas the batch pipeline computes exact `count_distinct` over URL hostname; live and historical `observed_source_count` values will therefore differ slightly.

## Where to start

1. Read `notebooks/gdelt_noaa_exploration.ipynb` for what the data looks like.
2. Work through the TODOs in `notebooks/gdelt_noaa_starter.ipynb`.
3. Create the files in `docs/STRUCTURE.md` as you reach each step of the build order below.

**Build order:** parsing + tests → batch layer (NOAA + one year of GDELT) → Postgres → dashboard (first demo) → poller + Kafka + streaming → model.

## Conventions

- Never commit data or credentials. `data/` and `.env` are git-ignored.
- Work on a branch and open a pull request into `dev`. CI runs ruff and pytest.
- Run `make fmt` before committing.
- Notebook outputs are stripped on commit (`uv run nbstripout --install` once per clone).

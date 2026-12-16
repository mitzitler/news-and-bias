# Planned code structure

This is the layout the repo is set up for. These files don't exist yet: create each one when you start on that step. The `Makefile` already has a command for each step (`make help`).

```
src/news_and_bias/
├── __init__.py          (exists: marks the package so `uv sync` can install it)
├── config.py            settings from .env
├── schemas.py           GDELT / NOAA column definitions, Spark schemas
├── parsing.py           shared parsers  ← start here, with tests
├── population.py        make population (Census estimates, per-capita join)
├── ingest/
│   ├── __init__.py
│   ├── poller.py        make poll
│   ├── download.py      md5-checked download into DATA_ROOT/raw/gdelt/
│   └── publish.py       one Kafka message per GKG row
├── stream/
│   ├── __init__.py
│   └── handler.py       make stream
├── batch/
│   ├── __init__.py
│   ├── backfill.py      make backfill
│   ├── clean.py         make clean-data
│   ├── join.py          make join
│   └── train.py         make train
└── serving/
    ├── __init__.py
    ├── postgres.py
    └── dashboard_data.py
dashboard/app.py         make dashboard
scripts/seed_dashboard.py  make seed-dashboard
sql/bigquery_gkg_pull.sql
sql/postgres_schema.sql
tests/test_parsing.py    make test
```

Every subfolder of `src/news_and_bias/` needs an empty `__init__.py` so Python can import it.

## Build order

parsing + tests → batch layer (NOAA + one year of GDELT) → Postgres → dashboard (first demo) → poller + Kafka + streaming → model.

## What each file does

### `config.py`
Loads `.env` once (python-dotenv's `load_dotenv()`) and exposes the settings from `.env.example`: `DATA_ROOT`, `KAFKA_BOOTSTRAP`, `KAFKA_TOPIC_GKG`, `POSTGRES_URL`, `GCP_PROJECT`. Other modules import settings from here instead of reading `os.environ` themselves.

### `schemas.py`
GDELT 2.0 files are tab-separated with **no header row**, so the column names have to come from here: Events (61 columns), Mentions (16) and GKG (27, the main table for this project). The exploration notebook has all three lists. For NOAA, list only the columns you keep. The streaming job also needs explicit Spark `StructType` schemas, because streaming sources can't infer them.

### `parsing.py`
Small pure functions shared by both layers, so they're easy to unit test.

| Input | Format |
|---|---|
| GKG `Themes` | `THEME;THEME;…` |
| GKG `V2Locations` | `type#name#country#ADM1#ADM2#lat#long#featureID#offset;…` A few entries have a stray `#` in the name, so check the field count. |
| GKG `Counts` | `TYPE#number#object#loctype#locname#country#ADM1#lat#long#featureID;…` |
| GKG `V2Tone` | `tone,positive,negative,polarity,activity_density,self_ref_density,word_count` |
| NOAA `DAMAGE_PROPERTY` / `DAMAGE_CROPS` | `"25.00K"`, `"1.5M"`, `"0.00K"` or empty |
| NOAA `BEGIN_DATE_TIME` | `"16-MAY-25 13:42:00"`, local time |
| NOAA `CZ_TIMEZONE` | `"CST-6"` means UTC−6; `"GST10"` means UTC+10 |

Join keys: GDELT `adm1` `USTX` → postal `TX`. GDELT `adm2` `TX201` = postal + county FIPS, which matches NOAA state + `CZ_FIPS` when `CZ_TYPE == "C"`. NOAA `STATE` is a full name (`TEXAS`) and includes marine zones such as "LAKE ERIE" to drop.

### `ingest/poller.py`: speed layer, step 1
Every ~15 minutes:
1. Read `https://data.gdeltproject.org/gdeltv2/lastupdate.txt` (`<bytes> <md5> <url>` per line).
2. Skip files already processed (remember the last timestamp handled).
3. Download the zip. It may 404 for a few minutes after being listed, so retry later.
4. Check the md5, then save the raw zip under `DATA_ROOT/raw/gdelt/` **first** (backup + replay).
5. Publish rows to Kafka (`KAFKA_TOPIC_GKG`) with `publish.py`: one JSON message per web-sourced row, keyed by GKG record id, fields in `schemas.GKG_MESSAGE_SCHEMA`. No topic filter, so the stream can count baseline volume too.
6. Save the file's timestamp to `DATA_ROOT/state/poller_last_seen.txt`, so a restart doesn't republish it. A file that fails partway is retried whole, so the stream should drop duplicate record ids.

### `stream/handler.py`: speed layer, step 2
Spark Structured Streaming: Kafka → parse → keep `NATURAL_DISASTER_*` articles with US locations → score with the newest model in `DATA_ROOT/models/` → write events to Parquet and live aggregates to Postgres.
- Reading Kafka needs the `spark-sql-kafka-0-10_<scala>:<spark version>` package matching your Spark.
- Set a `checkpointLocation` so the job can restart without losing its place.
- `foreachBatch` is the simplest way to write each micro-batch to Postgres.

### `batch/backfill.py`: batch layer, step 0
- Historical GDELT: `sql/bigquery_gkg_pull.sql` → export → `DATA_ROOT/raw/gdelt_history/`, or download files listed in `gdeltv2/masterfilelist.txt`.
- NOAA: the newest `StormEvents_details-*_dYYYY_c*.csv.gz` per year from `https://www.ncei.noaa.gov/pub/data/swdi/stormevents/csvfiles/` → `DATA_ROOT/raw/noaa/`.
- Years: 2015 onward (when GDELT 2.0 starts). NOAA lags about 3.5 months, so the current year is partial.

### `batch/clean.py`: batch layer, step 1
Raw → cleaned Parquet under `DATA_ROOT/clean/{gdelt,noaa}/`, partitioned by date.
- GKG: explode themes and locations, keep disaster themes + US locations, parse tone and counts.
- NOAA: damage → dollars, local time → UTC, drop marine zones, add postal code and county key.

### `batch/join.py`: batch layer, step 2
Decide as a team:
- grain: state-day or county-day?
- time window: how many days around a NOAA event count as coverage?
- theme → `EVENT_TYPE` mapping (e.g. `NATURAL_DISASTER_FLOOD*` → Flood, Flash Flood)

Outputs: a training table for `train.py` and historical aggregates for the serving store.

### `batch/train.py`: batch layer, step 3
A Poisson GLM predicts a state-day's disaster `article_count` from NOAA damage, deaths, injuries and event count, the hazard, the state's Census population, and baseline news volume. State dummies are off by default, since they would absorb the state gaps the findings look for. Coverage below the prediction is the "lack of coverage" signal. The holdout is the last dates, not a random sample of rows. Saved to `DATA_ROOT/models/<version>/` so the streaming job loads the newest one with `load_latest_model(spark)`; live rows have no NOAA record yet, so they score with zero impact (expected coverage from volume, population and hazard alone).

### `serving/postgres.py`
Writes aggregates to Postgres and reads them for the dashboard. Both layers write here: historical aggregates from `join.py`, live aggregates from the streaming job.

### `dashboard/app.py`
Streamlit, reading only from Postgres. Three tabs:
- coverage gap: US map (Plotly choropleth) of one disaster type's coverage by state, plus a scatter of coverage against NOAA deaths and damage
- disaster timeline: articles per day for the 14 days after one NOAA onset
- live: the newest stream windows, and model scores once they exist

Data shaping lives in `serving/dashboard_data.py` so it can be unit tested without Streamlit. `scripts/seed_dashboard.py` fills a local database with synthetic rows for development.

### `sql/bigquery_gkg_pull.sql`
Query `gdelt-bq.gdeltv2.gkg_partitioned`. BigQuery bills by bytes scanned and GKG is huge:
- always filter on `_PARTITIONTIME`
- select only the columns you need (never `SELECT *`)
- check the byte estimate in the console before running

Filter to `V2Themes LIKE '%NATURAL_DISASTER%'` and US locations (`V2Locations LIKE '%#US#%'`).

### `sql/postgres_schema.sql`
Likely tables: historical aggregates (place, day, NOAA events/deaths/damage, article counts), live aggregates (same keys), and scored events for the live panel.

When you create this file, add it back to the `postgres` service in `docker-compose.yml` so it runs on first start:
```yaml
    volumes:
      - pgdata:/var/lib/postgresql/data
      - ./sql/postgres_schema.sql:/docker-entrypoint-initdb.d/01_schema.sql:ro
```
To re-run it after changes: `docker compose down -v && make up` (this deletes the database's data).

### `tests/test_parsing.py`
Unit tests for `parsing.py` using small sample strings like the ones in the table above. `make test` and CI run everything in `tests/`.
